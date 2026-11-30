-- Control-flow transform for script mode (P18) -- the EXPAND half.
--
-- Per plan/modules/18-script.md sec.3.2 the script pipeline is:
--   parse -> subset check -> TRANSFORM -> printer -> load -> trace.
-- This module is the transform. It implements the half that needs NO control-
-- flow operators: a numeric `for i = a, b (, step)` whose bounds are
-- compile-time constants is UNROLLED into a straight-line block (the body
-- repeated once per trip, with the loop variable replaced by its value).
--
-- Why expand (the user's directive, 2026-12-01: "数量确定时展开有助于某些执行
-- 器或运行时优化算子"): P15's trace records the op sequence executed on one
-- forward pass and assembles a pir::Program (plan/modules/15-to-static.md
-- sec.1: "跑一遍前向,录下算子序列"). Unrolled code has no control flow, so the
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
         local copy = deepcopy(node)
         local k = 2
         while copy[k] do
            copy[k] = transform_block(copy[k], state)
            k = k + 1
         end
         out[#out + 1] = copy

      elseif tag == "While" then
         local copy = deepcopy(node)
         copy[2] = transform_block(copy[2], state)
         out[#out + 1] = copy

      elseif tag == "Do" then
         local copy = deepcopy(node)
         -- Do's body statements are its numeric fields
         local inner = transform_block(copy, state)
         for k = 1, #inner do
            out[#out + 1] = inner[k]
         end

      elseif tag == "Repeat" then
         local copy = deepcopy(node)
         copy[1] = transform_block(copy[1], state)
         out[#out + 1] = copy

      elseif tag == "Function" then
         local copy = deepcopy(node)
         copy[2] = transform_block(copy[2], state)
         out[#out + 1] = copy

      else
         out[#out + 1] = node
      end
   end
   return out
end

-- Public: transform a Function node's body in place (returns the same node,
-- with numeric-for loops whose bounds are compile-time constants unrolled).
-- Returns func_node, report where report = { expanded = {...}, skipped = {...} }.
function transform.transform(func_node)
   local state = { expanded = {}, skipped = {} }
   func_node[2] = transform_block(func_node[2], state)
   return func_node, state
end

return transform
