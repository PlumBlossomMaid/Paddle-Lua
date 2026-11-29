-- Source-contract smoke for script mode (lua/paddle/jit/_contract.lua).
-- Verifies plan/modules/18-script.md sec.2.3: extract -> line-aligned re-load
-- -> string.dump byte-compare. Run from E:\code\paddle-lua via luajit.

package.path = "lua/?.lua;lua/paddle/_vendor/?.lua;" .. package.path
local contract = require "paddle.jit._contract"

local npass, nfail = 0, 0

local function expect_match(name, fn)
   local ok, why = contract.verify(fn)
   if ok then
      npass = npass + 1
   else
      nfail = nfail + 1
      print("FAIL(expected match) " .. name .. ": " .. tostring(why))
   end
end

local function expect_reject(name, fn, needle)
   local ok, why = contract.verify(fn)
   if not ok and (not needle or tostring(why):find(needle, 1, true)) then
      npass = npass + 1
   else
      nfail = nfail + 1
      print("FAIL(expected reject" .. (needle and (" (" .. needle .. ")") or "")
         .. ") " .. name .. ": " .. tostring(why))
   end
end

-- (1) multi-line anonymous function assigned to a local
local probe_self = function(a, b)
   local s = a + b
   if s > 0 then
      return s
   end
   return -s
end
expect_match("multi-line local f = function", probe_self)

-- (2) one-liner
local one_line = function(x) return x * 2 end
expect_match("one-liner", one_line)

-- (3) vararg
local varargs = function(...)
   return select("#", ...)
end
expect_match("vararg", varargs)

-- (4) `local function f` statement form (non-recursive: no upvalue capture)
local function helper(a, b)
   return a * b + 1
end
expect_match("local function (non-recursive helper)", helper)

-- (5) deeper nesting / long body
local deep = function(t)
   local acc = 0
   for i = 1, #t do
      if t[i] > 0 then
         acc = acc + t[i]
      else
         acc = acc - t[i]
      end
   end
   return acc
end
expect_match("control-flow heavy", deep)

-- (6) function defined from a STRING chunk: no file source -> must reject
local from_string = load("local x = 1 return function(y) return x + y end")()
expect_reject("string-chunk function", from_string, "no source file")

print(("contract: %d checks, %d fail"):format(npass + nfail, nfail))
if nfail == 0 then
   print("CONTRACT_SMOKE PASS")
end
