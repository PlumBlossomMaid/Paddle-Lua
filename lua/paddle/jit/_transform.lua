-- Control-flow transform for script mode (P18) -- the EXPAND half.
--
-- Per plan/modules/18-script.md sec.3.2 the script pipeline is:
--   parse -> subset check -> TRANSFORM -> printer -> load -> trace.
-- This module is the transform. It implements the half that needs NO control-
-- flow operators: a numeric `for i = a, b (, step)` whose bounds are
-- compile-time constants is UNROLLED into a straight-line block (the body
-- repeated once per trip, with the loop variable replaced by its value).
--
-- Why expand (the user's directive, 2026-12-01: "expanding when the count is fixed helps
-- some executors or runtime op optimisation"): P15's trace records the op sequence executed on one
-- forward pass and assembles a pir::Program (plan/modules/15-to-static.md
-- sec.1: "run one forward pass, record the op sequence"). Unrolled code has no control flow, so the
-- existing trace records it perfectly and the runtime sees each trip's ops
-- separately (which executors can fuse/optimize). This mirrors Paddle's own
-- dy2static: convert_range (python/paddle/jit/dy2static/convert_operators.py:
-- 703-736) returns Python `range(*args)` -- trace-time expansion -- when all
-- bounds are Python ints, and `paddle.arange(...)` -> while_loop only when a
-- bound is a Tensor.
--
-- NOT implemented here (needs cond / while_loop operators, which paddle-lua
-- does not yet expose at the Lua level; adding them touches paddle_core, which
-- needs sign-off): `if` -> cond, `while` -> while_loop, and a numeric `for`
-- with a non-constant (runtime) bound. Those statements pass through this
-- transform unchanged for now; the subset checker already vetted them as
-- in-subset. A constant-bound numeric for whose body assigns the loop
-- variable is also skipped (substitution would be wrong).

local transform = {}

-- ---------------------------------------------------------------------------
-- AST helpers
-- ---------------------------------------------------------------------------

local function deepcopy(node)
   if type(node) ~= "table" then
      return node
   end
   local copy = {}
   for k, v in pairs(node) do
      copy[k] = deepcopy(v)
   end
   return copy
end

-- Compile-time constant folding: evaluate an expression whose value is known
-- at compile time -- numeric literals, parentheses, unary minus, and arithmetic
-- on constants. Returns the numeric value, or nil if not statically known.
-- inf/nan results are NOT folded (the number printer cannot re-emit them
-- portably), so e.g. `1/0` or `(-1)^0.5` stays unfolded and such a loop needs a
-- while_loop operator instead.
-- Extends the expandable set from literal bounds (`for i = 1, 5`) to computed
-- ones (`for i = 1, 2 + 3`, `for i = 1, 10, 2 * 1`).
local function eval_const(node)
   if type(node) ~= "table" then
      return nil
   end
   local tag = node.tag
   if tag == "Number" then
      return tonumber(node[1])
   elseif tag == "Paren" then
      return eval_const(node[1])
   elseif tag == "Op" then
      local op = node[1]
      if op == "unm" then
         local v = eval_const(node[2])
         if v == nil then
            return nil
         end
         return -v
      end
      local a = eval_const(node[2])
      local b = eval_const(node[3])
      if a == nil or b == nil then
         return nil
      end
      local v
      if op == "add" then
         v = a + b
      elseif op == "sub" then
         v = a - b
      elseif op == "mul" then
         v = a * b
      elseif op == "div" then
         if b == 0 then
            return nil
         end
         v = a / b
      elseif op == "mod" then
         if b == 0 then
            return nil
         end
         v = a % b
      elseif op == "pow" then
         v = a ^ b
      else
         return nil -- comparisons/logic are boolean, not trip counts
      end
      if v ~= v or v == math.huge or v == -math.huge then
         return nil
      end
      return v
   end
   return nil
end

-- Boolean constant evaluation (Lua truthiness: only nil/false are falsy).
-- Returns true / false, or nil if the value is not statically known. Folds
-- numeric comparisons and logic on constants, so a compile-time-known branch
-- (if 1 < 2 then ... end) can be resolved and its dead arm dropped.
local function eval_bool(node)
   if type(node) ~= "table" then
      return nil
   end
   local tag = node.tag
   if tag == "Number" or tag == "String" or tag == "Table" or tag == "Function" then
      return true -- Lua truthiness: any non-nil/false value is truthy
   elseif tag == "Nil" or tag == "False" then
      return false
   elseif tag == "True" then
      return true
   elseif tag == "Paren" then
      return eval_bool(node[1])
   elseif tag == "Op" then
      local op = node[1]
      if op == "not" then
         local v = eval_bool(node[2])
         if v == nil then
            return nil
         end
         return not v
      elseif op == "and" then
         local l = eval_bool(node[2])
         if l == nil then
            return nil
         end
         if not l then
            return false
         end
         return eval_bool(node[3])
      elseif op == "or" then
         local l = eval_bool(node[2])
         if l == nil then
            return nil
         end
         if l then
            return true
         end
         return eval_bool(node[3])
      elseif op == "eq" or op == "ne" or op == "lt" or op == "le"
         or op == "gt" or op == "ge" then
         local a = eval_const(node[2])
         local b = eval_const(node[3])
         if a == nil or b == nil then
            return nil
         end
         if op == "eq" then
            return a == b
         elseif op == "ne" then
            return a ~= b
         elseif op == "lt" then
            return a < b
         elseif op == "le" then
            return a <= b
         elseif op == "gt" then
            return a > b
         else
            return a >= b
         end
      end
   end
   return nil
end

-- Replace every Id named `name` with a Number literal `value` (deep copy).
local function substitute(node, name, value)
   if type(node) ~= "table" then
      return node
   end
   if node.tag == "Id" and node[1] == name then
      return { value, tag = "Number", line = node.line }
   end
   local copy = {}
   for k, v in pairs(node) do
      copy[k] = substitute(v, name, value)
   end
   return copy
end

-- Collect the names that are ASSIGNMENT TARGETS anywhere in a block (Set
-- targets, Local/Localrec declarations, Fornum loop vars). Used to detect a
-- body that reassigns the loop variable, which we cannot expand.
local function collect_assigned(block, into)
   into = into or {}
   for i = 1, #block do
      local node = block[i]
      local tag = node.tag
      if tag == "Set" then
         for j = 1, #node[1] do
            local t = node[1][j]
            if t.tag == "Id" then
               into[t[1]] = true
            end
         end
      elseif tag == "Local" then
         for j = 1, #node[1] do
            local t = node[1][j]
            if t.tag == "Id" then
               into[t[1]] = true
            end
         end
      elseif tag == "Localrec" then
         local v = node[1][1]
         if v.tag == "Id" then
            into[v[1]] = true
         end
      elseif tag == "Fornum" then
         into[node[1][1]] = true
         local body = (#node >= 5) and node[5] or node[4]
         collect_assigned(body, into)
      elseif tag == "Forin" then
         local body = node[3]
         collect_assigned(body, into)
      elseif tag == "If" then
         local k = 2
         while node[k] do
            collect_assigned(node[k], into)
            k = k + 1
         end
      elseif tag == "While" then
         collect_assigned(node[2], into)
      elseif tag == "Do" then
         -- body statements are the node's own numeric fields
         collect_assigned(node, into)
      elseif tag == "Repeat" then
         collect_assigned(node[1], into)
      elseif tag == "Function" then
         collect_assigned(node[2], into)
      end
   end
   return into
end

-- Number of trips for `for i = from, to, step`. Mirrors Lua's numeric-for
-- semantics: default step 1; zero trips if the sign of (to-from) disagrees
-- with the step's sign.
local function trip_count(from, to, step)
   if step == 0 then
      return nil, "zero step"
   end
   local diff = to - from
   if (diff >= 0 and step < 0) or (diff <= 0 and step > 0) then
      return 0
   end
   return math.floor(diff / step) + 1
end

-- Does this block contain a `break` that belongs to the loop being expanded?
-- A `break` directly in the body (or inside an if/do nested in it, which has
-- no loop of its own) would lose its enclosing loop once the `for` is unrolled
-- into straight-line code -- it would then break the WRONG enclosing loop, or
-- error with "break outside a loop" if there is none. So the transform must
-- NOT unroll such a loop. A `break` inside a nested while/for/repeat belongs
-- to THAT loop, so those are not recursed into.
local function has_own_break(block)
   for i = 1, #block do
      local node = block[i]
      local tag = node.tag
      if tag == "Break" then
         return true
      elseif tag == "If" then
         local k = 2
         while node[k] do
            if has_own_break(node[k]) then
               return true
            end
            k = k + 1
         end
      elseif tag == "Do" then
         -- body statements are the node's own numeric fields
         if has_own_break(node) then
            return true
         end
      end
      -- While / Fornum / Forin / Repeat / Function: a break inside belongs to
      -- that inner loop (and closures are rejected by the subset checker).
   end
   return false
end

-- Try to unroll a Fornum with constant bounds. Returns a list of statements,
-- or nil if it cannot be expanded (non-constant bound, or the body assigns the
-- loop variable). `state` accumulates notes about what was skipped.
local function try_expand(node, state)
   local var = node[1][1]
   local from_c = eval_const(node[2])
   local to_c = eval_const(node[3])
   local step_c = eval_const(node[4]) -- nil when there is no step clause
   if from_c == nil or to_c == nil then
      state.skipped[#state.skipped + 1] = {
         line = node.line,
         why = "non-constant bound (needs while_loop operator)",
      }
      return nil
   end
   if step_c == nil and #node >= 5 then
      -- a step clause is present but non-constant
      state.skipped[#state.skipped + 1] = {
         line = node.line,
         why = "non-constant step (needs while_loop operator)",
      }
      return nil
   end
   local step = step_c or 1
   local body = (#node >= 5) and node[5] or node[4]

   local count, why = trip_count(from_c, to_c, step)
   if count == nil then
      state.skipped[#state.skipped + 1] = { line = node.line, why = why }
      return nil
   end

   -- Guard against runaway expansion from a huge constant range.
   if count > 4096 then
      state.skipped[#state.skipped + 1] = {
         line = node.line,
         why = ("constant range too large to expand (%d trips)"):format(count),
      }
      return nil
   end

   -- Do not expand if the body reassigns the loop variable.
   local assigned = collect_assigned(body)
   if assigned[var] then
      state.skipped[#state.skipped + 1] = {
         line = node.line,
         why = "body assigns the loop variable",
      }
      return nil
   end

   -- Do not expand if the body has a `break` of its own: unrolling removes the
   -- loop the break targets, so it would break the wrong loop or error.
   if has_own_break(body) then
      state.skipped[#state.skipped + 1] = {
         line = node.line,
         why = "body contains `break`",
      }
      return nil
   end

   local out = {}
   for trip = 0, count - 1 do
      local value = from_c + trip * step
      for s = 1, #body do
         out[#out + 1] = substitute(deepcopy(body[s]), var, value)
      end
   end
   state.expanded[#state.expanded + 1] = {
      line = node.line,
      trips = count,
      var = var,
   }
   return out
end

-- Try to simplify an `if` whose conditions are compile-time constants: return
-- the block of the branch that is always taken (the then-block for a true
-- cond, the elseif body for a false-then-true, the else block for an
-- all-false), or nil if the first condition is a runtime value (leave the
-- whole if alone -- that needs a cond operator). The alternating structure is
-- { cond1, then1, cond2, then2, ..., [else-block] } (18-script.md sec.2 note).
local function simplify_if(node)
   local i = 1
   while node[i] do
      if node[i + 1] then
         -- condition node[i] with body block node[i+1]
         local c = eval_bool(node[i])
         if c == nil then
            return nil -- runtime condition: keep the whole if
         elseif c then
            return node[i + 1] -- this branch is always taken
         end
         i = i + 2 -- condition false: drop it and try the next arm
      else
         return node[i] -- a bare else block
      end
   end
   -- every branch false and no else: the whole if is a no-op
   return {}
end

-- Try to simplify a `while` with a compile-time-constant condition: a false
-- condition means the body never runs (dead loop -> empty block); a true or
-- runtime condition is kept as-is (a `while true` is a real infinite loop and
-- a runtime condition needs a while_loop operator). Returns true (eliminate),
-- false (keep), or nil (runtime condition).
local function while_cond_is_false(node)
   local c = eval_bool(node[1])
   if c == nil then
      return nil
   end
   return not c
end

-- Drop statements after a `return` in a straight-line block: they are
-- unreachable. Needed after branch elimination -- resolving `if c then
-- return x end` followed by a trailing `return -1` leaves two returns in a
-- row, and the top-level of a Lua function body rejects a statement after a
-- return (luajit: "'end' expected near 'return'"). Returns a (possibly
-- shorter) block.
local function trim_after_return(block)
   for i = 1, #block do
      if block[i].tag == "Return" then
         local out = {}
         for k = 1, i do
            out[k] = block[k]
         end
         return out
      end
   end
   return block
end

-- forward decl
local transform_block

transform_block = function(block, state)
   local out = {}
   for i = 1, #block do
      local node = block[i]
      local tag = node.tag

      if tag == "Fornum" then
         local expanded = try_expand(node, state)
         if expanded then
            -- recurse: a nested loop inside an expanded trip may itself expand
            for k = 1, #expanded do
               out[#out + 1] = expanded[k]
            end
         else
            -- keep it; recurse into its body so nested loops still expand
            local copy = deepcopy(node)
            local body = (#copy >= 5) and copy[5] or copy[4]
            local newbody = transform_block(body, state)
            if #copy >= 5 then
               copy[5] = newbody
            else
               copy[4] = newbody
            end
            out[#out + 1] = copy
         end

      elseif tag == "If" then
         -- A compile-time-constant condition resolves the branch at compile
         -- time: emit only the branch that is always taken (the dead arm is
         -- dropped, and no cond operator is needed). A runtime condition keeps
         -- the whole if (it needs a cond operator -- operator half).
         local taken = simplify_if(node)
         if taken then
            state.eliminated[#state.eliminated + 1] = {
               line = node.line,
               what = "constant `if` condition",
            }
            local newb = transform_block(taken, state)
            for k = 1, #newb do
               out[#out + 1] = newb[k]
            end
         else
            local copy = deepcopy(node)
            local k = 2
            while copy[k] do
               copy[k] = transform_block(copy[k], state)
               k = k + 1
            end
            out[#out + 1] = copy
         end

      elseif tag == "While" then
         local dead = while_cond_is_false(node)
         if dead == true then
            -- constant-false condition: the body never runs -> eliminate
            state.eliminated[#state.eliminated + 1] = {
               line = node.line,
               what = "constant-false `while` (dead loop)",
            }
         else
            local copy = deepcopy(node)
            copy[2] = transform_block(copy[2], state)
            out[#out + 1] = copy
         end

      elseif tag == "Do" then
         local copy = deepcopy(node)
         -- Do's body statements are its numeric fields
         local inner = transform_block(copy, state)
         for k = 1, #inner do
            out[#out + 1] = inner[k]
         end

      elseif tag == "Repeat" then
         -- `repeat body until cond` is a POST-test loop: the body always runs
         -- once, THEN cond is tested. A constant-true cond therefore means
         -- the body runs exactly once -> fold to the body -- unless the body
         -- has a `break` of its own (folding would strip its loop, so the
         -- break would escape the WRONG enclosing loop or error). A
         -- constant-false cond is a real infinite loop and a runtime cond
         -- needs a while_loop operator: both are kept, with the body still
         -- recursed into so nested constant loops inside expand.
         local c = eval_bool(node[2])
         local body = node[1]
         if c == true and not has_own_break(body) then
            state.eliminated[#state.eliminated + 1] = {
               line = node.line,
               what = "constant-true `repeat` (runs once)",
            }
            local newb = transform_block(body, state)
            for k = 1, #newb do
               out[#out + 1] = newb[k]
            end
         else
            local copy = deepcopy(node)
            copy[1] = transform_block(copy[1], state)
            out[#out + 1] = copy
         end

      elseif tag == "Function" then
         local copy = deepcopy(node)
         copy[2] = transform_block(copy[2], state)
         out[#out + 1] = copy

      else
         out[#out + 1] = node
      end
   end
   -- Within a straight-line block, everything after a `return` is unreachable
   -- (and luajit rejects a statement after a top-level function return), so
   -- trim the tail. Applies at every nesting level, which is sound: a return
   -- exits the whole function.
   return trim_after_return(out)
end

-- Public: transform a Function node's body in place (returns the same node,
-- with numeric-for loops whose bounds are compile-time constants unrolled, and
-- constant-condition if/while constructs resolved / eliminated).
-- Returns func_node, report where report = { expanded = {...}, skipped = {...},
-- eliminated = {...} }.
function transform.transform(func_node)
   local state = { expanded = {}, skipped = {}, eliminated = {} }
   func_node[2] = transform_block(func_node[2], state)
   return func_node, state
end

return transform
