-- paddle.jit.to_static (P18 script mode) -- the user-facing entry point that
-- wires the five pipeline stages together (plan/modules/18-script.md sec.3.2):
--
--   source contract -> parse -> subset check -> control-flow transform
--                   -> printer -> load -> the transformed function
--
-- paddle.jit.to_static(fn) returns a NEW function that is semantically identical
-- to fn but with the control flow the transform can handle compiled: a numeric
-- `for` with compile-time-constant bounds is unrolled (see _transform.lua for
-- why that needs no control-flow operators -- P15's trace records the
-- straight-line op sequence). Constructs the transform cannot compile yet
-- (`if` / `while` / runtime-bound `for`, which need cond / while_loop
-- operators not yet exposed in paddle-lua) pass through unchanged.
--
-- Errors carry a line number and an actionable hint, in the format
--   paddle.jit.to_static: <file>:<line>: <message>
-- (design doc sec.4 example: "paddle.jit.to_static: my_forward.lua:23: unsupported generic
-- for"), because a user's forward function has a ~95% chance of grazing the
-- subset boundary and an opaque "unsupported node type 17" would make the
-- feature unusable.
--
-- Lua 5.1 subset (C3).

local M = {}

-- The vendored luacheck parser is required as `luacheck.parser`, which only
-- resolves if lua/paddle/_vendor is on package.path. Locate that dir from
-- THIS file's own chunk source so it works regardless of the caller's cwd,
-- and only prepend it if it is not already there (idempotent).
local function ensure_vendor_path()
   if package.path:find("paddle[/\\]_vendor", 1, true) then
      return
   end
   local info = debug.getinfo(2, "S")
   local src = info and info.source or ""
   src = src:sub(1, 1) == "@" and src:sub(2) or src
   -- This file is <...>/paddle/jit/to_static.lua -> vendor is <...>/paddle/_vendor
   local dir = src:match("^(.*)[/\\]jit[/\\]to_static%.lua$")
   if dir then
      package.path = dir .. "/_vendor/?.lua;" .. package.path
   end
end
ensure_vendor_path()

local parser = require "luacheck.parser"
local decoder = require "luacheck.decoder"
local printer = require "paddle.jit._printer"

-- 5.1 vs 5.2+ chunk loading: 5.1's load() only takes a function reader
-- (loadstring takes a string); 5.2+ load() takes the string directly.
-- This file must run on every target interpreter (C5), so pick whichever
-- accepts a string.
local load_chunk = loadstring or load
local subset = require "paddle.jit._subset"
local transform = require "paddle.jit._transform"
local contract = require "paddle.jit._contract"

-- Basename of a chunk name for error messages: strip the leading "@" and any
-- directory (design doc example shows "my_forward.lua", not a full path).
local function source_basename(chunkname)
   if type(chunkname) ~= "string" then
      return "?"
   end
   local s = chunkname:sub(1, 1) == "@" and chunkname:sub(2) or chunkname
   return s:match("([^/\\]+)$") or s
end

-- Parse the wrapped source; surface a luacheck SyntaxError as a script error.
local function parse_source(wrapped, chunkname)
   local ok, result = pcall(parser.parse, decoder.decode(wrapped))
   if ok then
      return result
   end
   if type(result) == "table" then
      error(("paddle.jit.to_static: %s:%s: %s"):format(
         source_basename(chunkname), tostring(result.line),
         tostring(result.msg)), 0)
   end
   error("paddle.jit.to_static: " .. tostring(result), 0)
end

-- Pull the scripted Function node out of the parsed wrapped chunk. The wrapper
-- is either `return function(...) ... end` (Case B) or
-- `local function NAME(...) ... end\nreturn NAME` (Case A).
local function find_function_node(ast)
   local first = ast[1]
   if first and first.tag == "Return" then
      return first[1]
   end
   if first and first.tag == "Localrec" then
      return first[2][1]
   end
   return nil
end

-- paddle.jit.to_static(fn) -> to_static'd function (semantically equal to fn).
-- Returns the new function. The second return value is the transform report
-- ({ expanded = {...}, skipped = {...} }) for callers that want to inspect
-- what was compiled.
function M.to_static(fn)
   if type(fn) ~= "function" then
      error("paddle.jit.to_static: expected a function", 2)
   end

   -- (1) source contract: the function must have file source that still
   -- matches its bytecode (debug.getinfo -> line-aligned re-load ->
   -- string.dump compare).
   local okc, why = contract.verify(fn)
   if not okc then
      error("paddle.jit.to_static: " .. tostring(why), 2)
   end

   -- (2) parse the (line-aligned) source into an AST.
   local chunkname = debug.getinfo(fn, "S").source
   local wrapped = contract.wrap(fn)
   if not wrapped then
      error("paddle.jit.to_static: could not reconstruct the source of fn", 2)
   end
   local ast = parse_source(wrapped, chunkname)

   -- (3) the scripted function node.
   local fnode = find_function_node(ast)
   if not fnode or fnode.tag ~= "Function" then
      error("paddle.jit.to_static: could not locate the function body", 0)
   end

   -- (4) subset check -- reject out-of-subset constructs with a line + hint.
   local oksub, errs = subset.check(fnode)
   if not oksub then
      local e = errs[1]
      -- Design-doc sec.3.1 format: the message, then the hint on its own
      -- "hint:" line (the hint is the actionable part; dropping it was the
      -- sec.4(2) error-quality gap). English text only (no CJK in Lua).
      local msg = ("paddle.jit.to_static: %s:%s: %s"):format(
         source_basename(chunkname), tostring(e.line), tostring(e.msg))
      if e.hint and e.hint ~= "" then
         msg = msg .. "\n  hint: " .. e.hint
      end
      error(msg, 0)
   end

   -- (5) control-flow transform (expand constant-trip numeric for loops).
   local _, report = transform.transform(fnode)

   -- (6) print the transformed AST back to Lua source.
   local src2 = printer.print(ast)

   -- (7) load and call to obtain the scripted function.
   local loader, lerr = load_chunk(src2, chunkname)
   if not loader then
      error("paddle.jit.to_static: re-load of the compiled source failed: "
         .. tostring(lerr), 0)
   end
   local okr, result = pcall(loader)
   if not okr or type(result) ~= "function" then
      error("paddle.jit.to_static: re-load did not yield a function: "
         .. tostring(result), 0)
   end
   return result, report
end

return M
