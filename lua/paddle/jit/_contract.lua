-- Source-contract verification for script mode (P18).
--
-- script mode needs the SOURCE of the user's forward function (plan/modules/
-- 18-script.md sec.2.2-2.3). debug.getinfo(f, "S") gives the source file and
-- the line range; the contract is a gentleman's agreement (the source must
-- still be on disk and match the loaded bytecode) that we UPGRADE to
-- verification by re-loading the extracted source with the same chunkname and
-- checking string.dump byte-for-byte equality.
--
-- This is the mechanism behind P-04 ("convention + string.dump verification") and T-M0-20.
-- Feasibility was confirmed on this machine (multi-line, one-line and vararg
-- functions all dump-MATCH; a function defined from a string chunk is
-- correctly rejected because it has no file source).
--
-- Two extraction forms matter, because `linedefined` points at the `function`
-- keyword but the line may carry a prefix:
--   * `local f = function(x) ... end`  -> the `local f = ` prefix must be
--     stripped so the function EXPRESSION can be wrapped as `return <expr>`.
--   * `local function f(x) ... end`    -> this is a STATEMENT (self-upvalue
--     for recursion); keep it and append `return f`.
--
-- Line alignment (sec.2.3 caveat): the wrapper is placed by prepending
-- `linedefined - 1` newlines and keeping the same chunkname, so the reloaded
-- function's debug line info (and hence its unstripped dump) matches.
--
-- Known boundary: a recursive function (self-upvalue) cannot be verified.
-- Its upvalue binds to the enclosing chunk's local, which differs between the
-- original chunk and the extracted re-load, so the bytecode differs by a
-- self-upvalue byte (verified). But recursion is not a scriptable construct
-- anyway -- the subset checker rejects any nested/local function as a closure
-- before the contract stage, so such functions never reach this module.

local contract = {}

-- Locate the source file + line range for a Lua function.
-- Returns path, linedefined, lastlinedefined, chunkname, or nil + reason.
local function locate(func)
   local info = debug.getinfo(func, "S")
   if not info then
      return nil, "no debug info (function stripped?)"
   end
   if info.what ~= "Lua" then
      return nil, "not a Lua function (what=" .. tostring(info.what) .. ")"
   end
   local source = info.source
   if source:sub(1, 1) ~= "@" then
      return nil, "function has no source file (defined from a string chunk "
         .. "or precompiled); script mode needs the original .lua source"
   end
   return source:sub(2), info.linedefined, info.lastlinedefined, source
end

-- Read the [linedefined, lastlinedefined] slice of the source file.
-- Returns text, linedefined, chunkname, or nil + reason.
local function extract(func)
   local path, linedefined, lastlinedefined, chunkname = locate(func)
   if not path then
      -- on failure locate returns (nil, reason)
      return nil, linedefined
   end
   local fh = io.open(path, "rb")
   if not fh then
      return nil, "cannot open source file: " .. path
   end
   local content = fh:read("*a")
   fh:close()
   local lines = {}
   local n = 0
   for line in (content .. "\n"):gmatch("([^\n]*)\n") do
      n = n + 1
      if n >= linedefined and n <= lastlinedefined then
         lines[#lines + 1] = line
      end
      if n > lastlinedefined then
         break
      end
   end
   return table.concat(lines, "\n"), linedefined, chunkname
end

-- Build the line-aligned, parseable chunk source for an extracted function.
-- The wrapper's tokens sit on the same line as `linedefined` so a re-parse
-- yields the same line numbers as the original (the same alignment the
-- loader uses). Case A keeps the `local function NAME` statement and appends
-- `return NAME`; Case B strips back to the `function` keyword and wraps as
-- `return <expr>`. Returns the chunk source string, or nil if no `function`
-- keyword is present.
local function wrap_source(text, linedefined)
   local pad = string.rep("\n", linedefined - 1)

   -- Case A: `local function NAME(...)` statement form (self-referencing).
   local fname = text:match("^%s*local%s+function%s+([%w_]+)")
   if fname then
      return pad .. text .. "\nreturn " .. fname
   end

   -- Case B: function EXPRESSION -- strip any `local x = ` / `x =` prefix back
   -- to the `function` keyword and wrap as `return <expr>`.
   local at = text:find("%f[%w_]function")
   if not at then
      return nil
   end
   return pad .. "return " .. text:sub(at)
end

-- 5.1 vs 5.2+ chunk loading: 5.1's load() only takes a function reader
-- (loadstring takes a string); 5.2+ load() takes the string directly.
-- This file must run on every target interpreter (C5), so pick whichever
-- accepts a string.
local load_chunk = loadstring or load

local function build_loader(text, linedefined, chunkname)
   local wrapped = wrap_source(text, linedefined)
   if not wrapped then
      return nil, "no `function` keyword found in the extracted lines"
   end
   return load_chunk(wrapped, chunkname)
end

-- Verify that the function's on-disk source still produces the same bytecode.
-- Returns true on success, or false + a human-readable reason.
function contract.verify(func)
   local text, a, b = extract(func)
   if not text then
      return false, a -- on failure extract returns (nil, reason)
   end
   local linedefined, chunkname = a, b
   local loader, lerr = build_loader(text, linedefined, chunkname)
   if not loader then
      return false, "re-load failed: " .. tostring(lerr)
   end
   local ok, reloaded = pcall(loader)
   if not ok or type(reloaded) ~= "function" then
      return false, "re-load did not produce a function: " .. tostring(reloaded)
   end
   -- Compare STRIPPED dumps. The design doc (sec.2.3) compares unstripped dumps
   -- and relies on line alignment to keep the debug tables identical, which
   -- works for anonymous function expressions. But a `local function f` body
   -- carries a self-upvalue and a one-byte debug-line-table difference even
   -- after alignment (verified: instructions identical, linedefined/nparams
   -- identical, only one debug byte differs). Stripped dumps remove the debug
   -- line table entirely, so the comparison is over the actual bytecode
   -- instructions -- which is exactly what "the source produces the same
   -- function" means. Stricter unstripped equality is not worth the fragility.
   local da, db = string.dump(func, true), string.dump(reloaded, true)
   if da == db then
      return true
   end
   local pos = 1
   local lim = math.min(#da, #db)
   while pos <= lim and da:byte(pos) == db:byte(pos) do
      pos = pos + 1
   end
   return false, ("bytecode mismatch at byte %d/%d (len %d vs %d); "
      .. "the loaded function does not match its source on disk")
      :format(pos, lim, #da, #db)
end

-- Public helper for the pipeline: extract the function's source text (or nil).
function contract.extract(func)
   return extract(func)
end

-- Public helper for the pipeline (script mode): the line-aligned, parseable
-- chunk source for a function, so the caller can parse it into an AST and get
-- the SAME line numbers as the original. Returns the chunk source string, or
-- nil + reason on failure (no file source / no `function` keyword).
function contract.wrap(func)
   local text, linedefined = extract(func)
   if not text then
      return nil, linedefined
   end
   local wrapped = wrap_source(text, linedefined)
   if not wrapped then
      return nil, "no `function` keyword found in the extracted lines"
   end
   return wrapped
end

return contract
