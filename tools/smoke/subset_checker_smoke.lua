-- Subset-checker smoke for script mode (lua/paddle/jit/_subset.lua).
-- Verifies: supported constructs PASS; each rejected construct FAILS with a
-- line number and hint. Run from E:\code\paddle-lua via luajit.

package.path = "lua/?.lua;lua/paddle/_vendor/?.lua;" .. package.path
local parser = require "luacheck.parser"
local decoder = require "luacheck.decoder"
local checker = require "paddle.jit._subset"

local npass, nfail = 0, 0

local function parse_fn(src)
   -- Wrap as a function, then hand the Function NODE to the checker (the
   -- scripted fn itself is depth-0 and must not be flagged as a closure).
   local ast = parser.parse(decoder.decode("local _fn = function(x) " .. src .. " end"))
   return ast[1][2][1] -- Local's value list's single Function node
end

local function check(src)
   return checker.check(parse_fn(src))
end

-- (1) Supported constructs must PASS. `x` is the function parameter (in scope).
local PASS_CASES = {
   "local y = x + 1",
   "local z = a < b and c > d",
   "if y > 0 then return y end",
   "if y > 0 then return 1 elseif y < 0 then return -1 else return 0 end",
   "local y = x",
   "local y = x while y > 0 do y = y - 1 end",
   "local y = x for i = 1, 10 do y = y + i end",
   "local y = x for i = 1, 10, 2 do y = y + i end",
   "local t = {1, 2, 3}",
   "local t = {a = 1, b = 2}",
   "return x * 2",
   "local w = f(x)",
   "x = x + 1", -- x is the parameter (local), so this is a local write -> ok
}

for i = 1, #PASS_CASES do
   local src = PASS_CASES[i]
   local ok, errs = check(src)
   if ok then
      npass = npass + 1
   else
      nfail = nfail + 1
      print("FAIL(expected pass) " .. src)
      for j = 1, #errs do
         print("  line " .. tostring(errs[j].line) .. ": " .. errs[j].msg)
      end
   end
end

-- (2) Rejected constructs must FAIL, each carrying a line number + hint.
-- Each entry: { src, expected_kind }
local REJECT_CASES = {
   { "for k, v in pairs(t) do y = k end", "Forin" },
   { "for k in ipairs(t) do y = k end", "Forin" },
   { "goto done", "Goto" },
   { "::done::", "Label" },
   { "local g = function(a) return x + a end", "Closure" },
   { "coroutine.create(f)", "Coroutine" },
   { "setmetatable(t, mt)", "Metatable" },
   { "local t = {a = x}", "DynTable" }, -- dynamic table item (non-constant)
   { "y2 = 5", "GlobalWrite" }, -- y2 is not a local/param
}

for i = 1, #REJECT_CASES do
   local src = REJECT_CASES[i][1]
   local want = REJECT_CASES[i][2]
   local ok, errs = check(src)
   if ok then
      nfail = nfail + 1
      print("FAIL(expected reject) " .. src)
   else
      -- find the expected kind among reported errors
      local found = false
      for j = 1, #errs do
         if errs[j].kind == want and errs[j].line and errs[j].hint ~= "" then
            found = true
         end
      end
      if found then
         npass = npass + 1
         print(("  reject ok (line %d, kind %s): %s"):format(errs[1].line, want, src))
      else
         nfail = nfail + 1
         print("FAIL(wrong kind/no line/hint) " .. src .. "  wanted " .. want)
         for j = 1, #errs do
            print("  got line " .. tostring(errs[j].line) .. " kind "
               .. tostring(errs[j].kind) .. ": " .. errs[j].msg)
         end
      end
   end
end

print(("subset_checker: %d checks, %d fail"):format(npass + nfail, nfail))
if nfail == 0 then
   print("SUBSET_CHECKER SMOKE PASS")
end
