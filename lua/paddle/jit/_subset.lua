-- Subset checker for script mode (P18).
--
-- Walks a luacheck AST and rejects anything outside the supported Lua subset
-- (plan/modules/18-script.md sec.3.1) BEFORE the control-flow transform runs.
-- The whole point is error quality (sec.4 note 2): every rejection carries a
-- line number and an actionable hint, because a user's forward function has a
-- ~95% chance of grazing the subset boundary and an opaque
-- "unsupported node type 17" would make the feature unusable.
--
-- Supported:  arithmetic/comparison/logic, local decl + assign,
--             if/elseif/else, while, numeric for, function calls.
-- Rejected:   generic for (unbounded iteration), goto/label (C3),
--             nested closures / upvalue writes, coroutine use,
--             metatable access, dynamic (non-constant) table construction.
--
-- Scope tracking (a stack of local-name sets) is what lets us distinguish a
-- benign global READ (e.g. `paddle.zeros`) from a global/upvalue WRITE
-- (`x = ...` where x is not a local), which is the construct that cannot
-- become a graph edge.

local checker = {}

-- Calls that pull in constructs the static graph cannot express.
local BANNED_CALLS = {
      coroutine = true, -- coroutines (sec.3.1: coroutines not supported)
      setmetatable = true, -- metatable access (not supported)
   getmetatable = true,
   rawget = true,
   rawset = true,
   loadstring = true,
   load = true,
   require = true, -- side-effecting module load inside a scripted fn
}

local HINTS = {
   Forin = "use a numeric for (for i = 1, n do ... end), or move this iteration outside the to_static function",
   Goto = "to_static does not support goto/label (also violates C3: Lua 5.1 has no goto); restructure the control flow with if/while",
   Label = "to_static does not support goto/label (also violates C3); restructure the control flow with if/while",
   Closure = "to_static does not support nested closures; inline this logic, or lift it into a separate to_static function",
   GlobalWrite = "cannot assign to a non-local (global/upvalue) variable; declare it local, or return a value instead of writing external state",
   Coroutine = "to_static does not support coroutines; a coroutine cannot be represented as a static graph",
   Metatable = "to_static does not support metatable operations (setmetatable/getmetatable)",
   DynTable = "table construction only supports constants (numbers/strings/true/false/nil and nested constant tables); build dynamic content outside the to_static function",
   OpSet = "compound assignment (+= etc.) is not supported; expand it into a plain assignment a = a + b",
}

local function err(node, kind, what)
   return {
      line = node.line,
      kind = kind,
      -- No "paddle.jit.to_static:" prefix here: the caller (to_static.lua)
      -- prepends "paddle.jit.to_static: <file>:<line>:" and appends the hint,
      -- so keeping a prefix here would double it.
      msg = ("unsupported %s"):format(what),
      hint = HINTS[kind] or "",
   }
end

-- forward decls for the mutually-recursive walkers
local walk_block, walk_expr, walk_expr_list, walk_stmt

-- Is this expression a compile-time constant? Used for the "constant table
-- only" rule: a table item that isn't a literal (number/string/true/false/nil)
-- or a nested constant table is dynamic and rejected.
local function is_constant(node)
   local tag = node.tag
   if tag == "Number" or tag == "String" or tag == "Nil"
      or tag == "True" or tag == "False" then
      return true
   end
   if tag == "Table" then
      for i = 1, #node do
         local item = node[i]
         if item.tag == "Pair" then
            if not is_constant(item[1]) or not is_constant(item[2]) then
               return false
            end
         elseif not is_constant(item) then
            return false
         end
      end
      return true
   end
   return false
end

local Scope = {}
Scope.__index = Scope
function Scope.new(parent)
   return setmetatable({ parent = parent, names = {} }, Scope)
end
function Scope:declare(name)
   self.names[name] = true
end
function Scope:has(name)
   local s = self
   while s do
      if s.names[name] then
         return true
      end
      s = s.parent
   end
   return false
end

local function declare_list(scope, list)
   for i = 1, #list do
      local t = list[i]
      if t.tag == "Id" then
         scope:declare(t[1])
      end
   end
end

local function declare_params(scope, args)
   for i = 1, #args do
      local a = args[i]
      if a.tag == "Id" then
         scope:declare(a[1])
      end
      -- a Dots (...) is not a name; ignore
   end
end

-- forward decls for the mutually-recursive walkers
local walk_block, walk_expr, walk_expr_list

walk_expr = function(node, scope, state)
   local tag = node.tag

   if tag == "Function" then
      -- Any function nested inside the scripted body is a closure.
      state.errors[#state.errors + 1] = err(node, "Closure", "nested closure")
      -- Keep walking to also report upvalue writes inside it.
      local inner = Scope.new(scope)
      declare_params(inner, node[1])
      walk_block(node[2], inner, state)
      return
   end

   if tag == "Table" then
      for i = 1, #node do
         local item = node[i]
         if item.tag == "Pair" then
            if not is_constant(item[1]) or not is_constant(item[2]) then
               state.errors[#state.errors + 1]
                  = err(node, "DynTable", "dynamic table construction (only constant tables)")
            end
         elseif not is_constant(item) then
            state.errors[#state.errors + 1]
               = err(node, "DynTable", "dynamic table construction (only constant tables)")
         end
      end
      for i = 1, #node do
         local item = node[i]
         if item.tag == "Pair" then
            walk_expr(item[1], scope, state)
            walk_expr(item[2], scope, state)
         else
            walk_expr(item, scope, state)
         end
      end
      return
   end

   if tag == "Call" then
      -- Detect banned runtime functions: coroutine.*, setmetatable, ...
      -- The callee may be a bare `f(...)` (base is Id) or a `a.b(...)` /
      -- `a:b(...)` (base is Index/Invoke chain), e.g. coroutine.create(f).
      local base = node[1]
      local root = base
      while root.tag == "Index" do
         root = root[1]
      end
      local banned = root.tag == "Id" and BANNED_CALLS[root[1]] or nil
      if banned then
         local kind = root[1] == "coroutine" and "Coroutine" or "Metatable"
         state.errors[#state.errors + 1] = err(node, kind, root[1] .. " call")
      end
      for i = 1, #node do
         walk_expr(node[i], scope, state)
      end
      return
   end

   if tag == "Invoke" then
      for i = 1, #node do
         if i ~= 2 then -- [2] is the method-name String node
            walk_expr(node[i], scope, state)
         end
      end
      return
   end

   -- Id / Number / String / Nil / True / False / Dots / Op / Index / Paren:
   -- recurse into child expressions where present.
   for i = 1, #node do
      local child = node[i]
      if type(child) == "table" and child.tag then
         walk_expr(child, scope, state)
      end
   end
end

walk_expr_list = function(list, scope, state)
   for i = 1, #list do
      walk_expr(list[i], scope, state)
   end
end

-- An assignment target: for `x = ...`, if x is an Id not in scope it's a
-- global/upvalue write.
local function walk_assign_target(target, scope, state)
   if target.tag == "Id" and not scope:has(target[1]) then
      state.errors[#state.errors + 1]
                  = err(target, "GlobalWrite", ("assignment to non-local variable '%s'"):format(target[1]))
   end
   -- Index targets (t.k = v) are supported as long as t is local.
   if target.tag == "Index" then
      walk_expr(target[1], scope, state)
      walk_expr(target[2], scope, state)
   end
end

walk_block = function(block, scope, state)
   for i = 1, #block do
      local node = block[i]
      local tag = node.tag

      if tag == "Local" then
         if node[2] then
            walk_expr_list(node[2], scope, state)
         end
         declare_list(scope, node[1])
         -- targets themselves are fresh locals, not reads

      elseif tag == "Localrec" then
         local var = node[1][1]
         if var.tag == "Id" then
            scope:declare(var[1])
         end
         -- local function f() ... end : f's own body is a closure per sec.3.1?
         -- No -- `local function` at the scripted top level is the common way
         -- to write a helper; it only closes over its params + outer locals it
         -- reads. We allow reading but the Function walker still flags nested
         -- closures inside it. The function node itself is walked by walk_expr.
         walk_expr(node[2][1], scope, state)

      elseif tag == "Set" then
         for j = 1, #node[1] do
            walk_assign_target(node[1][j], scope, state)
         end
         walk_expr_list(node[2], scope, state)

      elseif tag == "OpSet" then
         state.errors[#state.errors + 1]
            = err(node, "OpSet", "compound assignment (+= etc.)")
         walk_expr(node[1], scope, state)
         walk_expr(node[2], scope, state)

      elseif tag == "If" then
         -- node = { cond, then-block, elseif-cond, elseif-block, ..., [else-block] }
         local i2 = 1
         while node[i2] do
            if node[i2 + 1] then
               walk_expr(node[i2], scope, state)
               walk_block(node[i2 + 1], Scope.new(scope), state)
               i2 = i2 + 2
            else
               walk_block(node[i2], Scope.new(scope), state)
               i2 = i2 + 1
            end
         end

      elseif tag == "While" then
         walk_expr(node[1], scope, state)
         walk_block(node[2], Scope.new(scope), state)

      elseif tag == "Do" then
         -- Do node IS the block; statements are its numeric fields.
         local inner = Scope.new(scope)
         for j = 1, #node do
            walk_stmt(node[j], inner, state)
         end

      elseif tag == "Repeat" then
         local inner = Scope.new(scope)
         walk_block(node[1], inner, state)
         walk_expr(node[2], inner, state) -- until cond sees the body's locals

      elseif tag == "Fornum" then
         walk_expr(node[2], scope, state)
         walk_expr(node[3], scope, state)
         if #node >= 5 then
            walk_expr(node[4], scope, state)
         end
         local inner = Scope.new(scope)
         inner:declare(node[1][1]) -- loop var
         local body = (#node >= 5) and node[5] or node[4]
         walk_block(body, inner, state)

      elseif tag == "Forin" then
         state.errors[#state.errors + 1] = err(node, "Forin", "generic for (pairs/ipairs)")
         -- still walk the iterator expressions for other errors
         walk_expr_list(node[2], scope, state)

      elseif tag == "Goto" then
         state.errors[#state.errors + 1] = err(node, "Goto", "goto")

      elseif tag == "Label" then
         state.errors[#state.errors + 1] = err(node, "Label", "label (::name::)")

      elseif tag == "Return" then
         for j = 1, #node do
            walk_expr(node[j], scope, state)
         end

      elseif tag == "Break" then
         -- supported (compiled into the enclosing while/numeric-for loop)

      elseif tag == "Call" or tag == "Invoke" then
         walk_expr(node, scope, state)

      else
         -- Unknown statement tag: don't silently pass (would be a hole in the
         -- subset); report it. Keeps the checker sound as luacheck evolves.
         state.errors[#state.errors + 1] = {
            line = node.line,
            kind = "Unknown",
                        msg = ("unknown statement type '%s'"):format(tostring(tag)),
                        hint = "this is a coverage gap in the script-mode subset checker, please report it",
         }
      end
   end
end

-- dispatch a single statement (used by the Do walker, whose fields are stmts)
walk_stmt = function(node, scope, state)
   walk_block({ node }, scope, state)
end

-- Public: check a scripted FUNCTION node (a luacheck `Function` node:
-- { [1]=params, [2]=body }). The scripted function itself is depth-0, so it is
-- NOT flagged as a closure -- only functions nested inside it are. Parameters
-- are declared as locals for the body scope.
-- Returns true if within the script-mode subset; otherwise false + a
-- sorted-by-line error list.
function checker.check(func_node)
   local scope = Scope.new(nil)
   declare_params(scope, func_node[1])
   local state = { errors = {} }
   walk_block(func_node[2], scope, state)
   if #state.errors == 0 then
      return true, nil
   end
   table.sort(state.errors, function(a, b)
      return (a.line or 0) < (b.line or 0)
   end)
   return false, state.errors
end

return checker
