-- AST -> Lua source printer for script mode (P18).
--
-- Renders a luacheck AST (lua/paddle/_vendor/luacheck/parser.lua) back to valid
-- Lua 5.1 source. The guarantee that matters is round-trip:
--   parse(print(parse(src)))  is structurally equal to  parse(src)
-- (ignoring the line/offset/end_offset range fields the parser attaches).
--
-- Minimal parenthesisation mirrors the parser's own left/right priority tables
-- (parser.lua:575-607), so `a..b..c`, `a^b^c`, `-a^2` etc. re-parse identically.
--
-- Out-of-subset constructs (Goto/Label/OpSet) are rejected here with a clear
-- message; in the script pipeline the subset checker runs before printing
-- (plan/modules/18-script.md §3.2), so these never reach the printer.

local printer = {}

-- ---------------------------------------------------------------------------
-- Operator tables (kept in sync with lua/paddle/_vendor/luacheck/parser.lua)
-- ---------------------------------------------------------------------------

-- left-binding priority of each binary operator (parser.lua:577-594)
local LEFT_PRI = {
   add = 10, sub = 10, mul = 11, mod = 11, pow = 14,
   div = 11, idiv = 11, band = 6, bor = 4, bxor = 5,
   shl = 7, shr = 7, concat = 9,
   ne = 3, eq = 3, lt = 3, le = 3, gt = 3, ge = 3,
   ["and"] = 2, ["or"] = 1
}

-- right-binding priority (parser.lua:597-607); differs only where associativity
-- is not plain left (pow is right-assoc, concat's right side is looser).
local RIGHT_PRI = {
   add = 10, sub = 10, mul = 11, mod = 11, pow = 13,
   div = 11, idiv = 11, band = 6, bor = 4, bxor = 5,
   shl = 7, shr = 7, concat = 8,
   ne = 3, eq = 3, lt = 3, le = 3, gt = 3, ge = 3,
   ["and"] = 2, ["or"] = 1
}

local UNARY_PRI = 12 -- parser.lua:559

-- binary operator -> source symbol
local OP_SYM = {
   add = "+", sub = "-", mul = "*", mod = "%", pow = "^",
   div = "/", idiv = "//", band = "&", bor = "|", bxor = "~",
   shl = "<<", shr = ">>", concat = "..",
   ne = "~=", eq = "==", lt = "<", le = "<=", gt = ">", ge = ">=",
   ["and"] = " and ", ["or"] = " or "
}

-- unary operator -> source symbol (parser.lua:552-558)
local UNARY_SYM = { ["not"] = "not ", unm = "-", bnot = "~", len = "#" }

local HUGE = math.huge
local INDENT = "   " -- 3 spaces, matching luacheck's own style

-- ---------------------------------------------------------------------------
-- scalars
-- ---------------------------------------------------------------------------

-- Render a number so that re-parsing it yields the same numeric value.
-- The luacheck parser stores a Number token's raw literal STRING (e.g. "1e-5",
-- "0x80000000"), so coerce it to a value first. LuaJIT's default tostring uses
-- %.14g, which can lose precision on the last bits; escalate precision until
-- the value round-trips exactly.
local function format_number(n)
   local val = tonumber(n)
   if val ~= val then -- NaN
      return "0/0"
   end
   for _, prec in ipairs({ 14, 15, 16, 17 }) do
      local s = string.format("%." .. prec .. "g", val)
      if tonumber(s) == val then
         return s
      end
   end
   return string.format("%.17g", val)
end

local ESCAPES = {
   ["\\"] = "\\\\", ["\""] = "\\\"", ["\n"] = "\\n", ["\r"] = "\\r",
   ["\t"] = "\\t", ["\a"] = "\\a", ["\b"] = "\\b", ["\f"] = "\\f",
   ["\v"] = "\\v"
}

-- Render a string value as a double-quoted literal that re-parses to the same
-- value. Non-printable / non-ASCII bytes become \ddd escapes.
local function format_string(s)
   local parts = { '"' }
   for i = 1, #s do
      local c = s:sub(i, i)
      local e = ESCAPES[c]
      if e then
         parts[#parts + 1] = e
      else
         local b = s:byte(i)
         if b < 32 or b > 126 then
            parts[#parts + 1] = string.format("\\%03d", b)
         else
            parts[#parts + 1] = c
         end
      end
   end
   parts[#parts + 1] = '"'
   return table.concat(parts)
end

-- Lua 5.1 reserved words (a String key matching one of these must stay [key]).
-- `goto` is included because the vendored luacheck lexer tokenizes it as a
-- keyword (it supports 5.2 goto), so a bare field `x.goto` would not re-parse;
-- emitting it as `x["goto"]` keeps the round-trip intact.
local RESERVED = {
   ["and"] = 1, ["break"] = 1, ["do"] = 1, ["else"] = 1, ["elseif"] = 1,
   ["end"] = 1, ["false"] = 1, ["for"] = 1, ["function"] = 1, ["goto"] = 1,
   ["if"] = 1, ["in"] = 1, ["local"] = 1, ["nil"] = 1, ["not"] = 1, ["or"] = 1,
   ["repeat"] = 1, ["return"] = 1, ["then"] = 1, ["true"] = 1, ["until"] = 1,
   ["while"] = 1
}

local function is_name(s)
   return type(s) == "string"
      and s:match("^[%a_][%w_]*$") ~= nil
      and not RESERVED[s]
end

-- ---------------------------------------------------------------------------
-- expressions
-- ---------------------------------------------------------------------------

-- Priority a node binds at (used to decide parenthesisation). Primary
-- expressions bind infinitely tight and are never wrapped by their parent.
local function self_priority(node)
   if node.tag == "Op" then
      if node[3] then -- binary: [1]=op, [2]=lhs, [3]=rhs
         return LEFT_PRI[node[1]]
      end
      return UNARY_PRI -- unary: [1]=op, [2]=operand
   end
   return HUGE -- Id / Number / String / Table / Function / Call / ... / Paren
end

local render_expr -- forward decl (functions/table recurse)
local render_block -- forward decl (render_function recurses into the body)
local render_stmt -- forward decl (render_block dispatches to it)

local function render_expr_list(list, level)
   local parts = {}
   for i = 1, #list do
      parts[#parts + 1] = render_expr(list[i], 0, level)
   end
   return table.concat(parts, ", ")
end

local function render_param_list(args, level)
   local parts = {}
   for i = 1, #args do
      local a = args[i]
      if a.tag == "Dots" then
         parts[#parts + 1] = "..."
      else
         parts[#parts + 1] = a[1] -- Id name
      end
   end
   return table.concat(parts, ", ")
end

-- Table constructor: positional items and `Pair` items.
local function render_table(node, level)
   local items = {}
   for i = 1, #node do
      local item = node[i]
      if item.tag == "Pair" then
         local key, value = item[1], item[2]
         if key.tag == "String" and is_name(key[1]) then
            items[#items + 1] = key[1] .. " = " .. render_expr(value, 0, level)
         else
            items[#items + 1] = "[" .. render_expr(key, 0, level) .. "] = "
               .. render_expr(value, 0, level)
         end
      else
         items[#items + 1] = render_expr(item, 0, level)
      end
   end
   return "{" .. table.concat(items, ", ") .. "}"
end

local function render_function(node, name, level, out)
   out[#out + 1] = "function"
   if name then
      out[#out + 1] = " " .. name
   end
   out[#out + 1] = "(" .. render_param_list(node[1], level) .. ")\n"
   render_block(node[2], level + 1, out) -- forward-referenced below
   out[#out + 1] = INDENT:rep(level) .. "end"
end

render_expr = function(node, min_pri, level)
   local tag = node.tag
   local s

   if tag == "Op" then
      if node[3] then
         local op = node[1]
         s = render_expr(node[2], LEFT_PRI[op], level)
            .. OP_SYM[op]
            .. render_expr(node[3], RIGHT_PRI[op], level)
      else
         s = UNARY_SYM[node[1]] .. render_expr(node[2], UNARY_PRI, level)
      end
   elseif tag == "Id" then
      s = node[1]
   elseif tag == "Number" then
      s = format_number(node[1])
   elseif tag == "String" then
      s = format_string(node[1])
   elseif tag == "Nil" then
      s = "nil"
   elseif tag == "True" then
      s = "true"
   elseif tag == "False" then
      s = "false"
   elseif tag == "Dots" then
      s = "..."
   elseif tag == "Table" then
      s = render_table(node, level)
   elseif tag == "Function" then
      local buf = {}
      render_function(node, nil, level, buf)
      s = table.concat(buf)
   elseif tag == "Index" then
      local base = render_expr(node[1], HUGE, level)
      local key = node[2]
      if key.tag == "String" and is_name(key[1]) then
         s = base .. "." .. key[1]
      else
         s = base .. "[" .. render_expr(key, 0, level) .. "]"
      end
   elseif tag == "Paren" then
      s = "(" .. render_expr(node[1], 0, level) .. ")"
   elseif tag == "Call" then
      local args = {}
      for i = 2, #node do
         args[#args + 1] = render_expr(node[i], 0, level)
      end
      s = render_expr(node[1], HUGE, level) .. "(" .. table.concat(args, ", ") .. ")"
   elseif tag == "Invoke" then
      local args = {}
      for i = 3, #node do
         args[#args + 1] = render_expr(node[i], 0, level)
      end
      s = render_expr(node[1], HUGE, level) .. ":" .. node[2][1]
         .. "(" .. table.concat(args, ", ") .. ")"
   else
      error("printer: unsupported expression tag '" .. tostring(tag) .. "'", 0)
   end

   if self_priority(node) < min_pri then
      s = "(" .. s .. ")"
   end
   return s
end

-- ---------------------------------------------------------------------------
-- statements / blocks
-- ---------------------------------------------------------------------------

render_block = function(block, level, out)
   for i = 1, #block do
      render_stmt(block[i], level, out) -- forward-referenced
   end
end

render_stmt = function(node, level, out)
   local tag = node.tag
   local pad = INDENT:rep(level)

   if tag == "Local" then
      out[#out + 1] = pad .. "local " .. render_expr_list(node[1], level)
      if node[2] and #node[2] > 0 then
         out[#out + 1] = " = " .. render_expr_list(node[2], level)
      end
      out[#out + 1] = "\n"

   elseif tag == "Localrec" then
      local buf = {}
      render_function(node[2][1], node[1][1][1], level, buf)
      out[#out + 1] = pad .. "local " .. table.concat(buf) .. "\n"

   elseif tag == "Set" then
      out[#out + 1] = pad .. render_expr_list(node[1], level)
         .. " = " .. render_expr_list(node[2], level) .. "\n"

   elseif tag == "OpSet" then
      error("printer: compound assignment is outside the script-mode subset", 0)

   elseif tag == "If" then
      -- The If node itself is the alternating condition/block list:
      -- { cond, then-block, elseif-cond, elseif-block, ..., [else-block] }.
      out[#out + 1] = pad .. "if " .. render_expr(node[1], 0, level) .. " then\n"
      render_block(node[2], level + 1, out)
      local i = 3
      while node[i] do
         if node[i + 1] then
            out[#out + 1] = pad .. "elseif " .. render_expr(node[i], 0, level)
               .. " then\n"
            render_block(node[i + 1], level + 1, out)
            i = i + 2
         else
            out[#out + 1] = pad .. "else\n"
            render_block(node[i], level + 1, out)
            i = i + 1
         end
      end
      out[#out + 1] = pad .. "end\n"

   elseif tag == "While" then
      out[#out + 1] = pad .. "while " .. render_expr(node[1], 0, level) .. " do\n"
      render_block(node[2], level + 1, out)
      out[#out + 1] = pad .. "end\n"

   elseif tag == "Do" then
      -- The Do node IS the block: its body statements are laid out directly in
      -- the node's numeric fields (parser.lua:705-712 passes the block as the
      -- node table), so render each in order.
      out[#out + 1] = pad .. "do\n"
      for i = 1, #node do
         render_stmt(node[i], level + 1, out)
      end
      out[#out + 1] = pad .. "end\n"

   elseif tag == "Repeat" then
      out[#out + 1] = pad .. "repeat\n"
      render_block(node[1], level + 1, out)
      out[#out + 1] = pad .. "until " .. render_expr(node[2], 0, level) .. "\n"

   elseif tag == "Fornum" then
      local block
      out[#out + 1] = pad .. "for " .. node[1][1] .. " = "
         .. render_expr(node[2], 0, level) .. ", " .. render_expr(node[3], 0, level)
      if #node >= 5 then -- [4]=step, [5]=block
         out[#out + 1] = ", " .. render_expr(node[4], 0, level)
         block = node[5]
      else
         block = node[4]
      end
      out[#out + 1] = " do\n"
      render_block(block, level + 1, out)
      out[#out + 1] = pad .. "end\n"

   elseif tag == "Forin" then
      out[#out + 1] = pad .. "for " .. render_expr_list(node[1], level)
         .. " in " .. render_expr_list(node[2], level) .. " do\n"
      render_block(node[3], level + 1, out)
      out[#out + 1] = pad .. "end\n"

   elseif tag == "Return" then
      local parts = {}
      for i = 1, #node do
         parts[#parts + 1] = render_expr(node[i], 0, level)
      end
      out[#out + 1] = pad .. "return " .. table.concat(parts, ", ") .. "\n"

   elseif tag == "Break" then
      out[#out + 1] = pad .. "break\n"

   elseif tag == "Label" then
      error("printer: goto/label is outside the script-mode subset (C3)", 0)

   elseif tag == "Goto" then
      error("printer: goto/label is outside the script-mode subset (C3)", 0)

   elseif tag == "Call" or tag == "Invoke" then
      out[#out + 1] = pad .. render_expr(node, 0, level) .. "\n"

   else
      error("printer: unsupported statement tag '" .. tostring(tag) .. "'", 0)
   end
end

-- Public: render a parsed block (luacheck parser.parse result) to Lua source.
function printer.print(block)
   local out = {}
   render_block(block, 0, out)
   local src = table.concat(out)
   if src:sub(-1) ~= "\n" then
      src = src .. "\n"
   end
   return src
end

return printer
