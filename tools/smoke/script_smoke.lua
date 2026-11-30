-- paddle.jit.script smoke (P18 script mode entry, plan/modules/18-script.md).
-- Verifies the full pipeline wired together: source contract -> parse ->
-- subset check -> transform (expand constant loops) -> printer -> load.
-- Run from repo root, x64 env (same PATH as the other smokes).
package.path = "./lua/?.lua;./lua/?/init.lua;" .. package.path
package.cpath = "./build-test/?.dll;" .. package.cpath

local paddle = require "paddle"
local jit = paddle.jit

local npass, nfail = 0, 0
local function ok(name, cond, detail)
   npass = npass + 1
   if not cond then
      nfail = nfail + 1
      print("FAIL " .. name .. (detail and (": " .. tostring(detail)) or ""))
   end
end

-- The function under test must live in a FILE (script reads its source from
-- disk via debug.getinfo). This one (defined in THIS file) has a constant-trip
-- numeric for loop the transform can unroll.
local function const_loop(x)
   local acc = 0
   for i = 1, 5 do
      acc = acc + i * x
   end
   return acc
end

-- (1) script(const_loop) returns a function equal to the original.
local f = jit.script(const_loop)
ok("returns a function", type(f) == "function", type(f))
local good = true
for _, x in ipairs({ 0, 1, 3, -2, 0.5 }) do
   if const_loop(x) ~= f(x) then
      good = false
   end
end
ok("constant-loop script is semantically equal", good)

-- (2) a loop-free function scripts fine too (no-op transform).
local function plain(x)
   return x * 3 + 1
end
local f2 = jit.script(plain)
ok("loop-free script equal", f2(4) == plain(4) and f2(-1) == plain(-1))

-- (3) runtime-dependent control flow PASSES THROUGH (script doesn't reject it;
-- it is in-subset; the transform leaves if/while/runtime-for for the
-- operator-dependent half). A function that reads x via a param can't be
-- compiled to a graph yet, but script() must still return a working fn.
local function dyn_branch(x)
   if x > 0 then
      return 1
   end
   return -1
end
local f3 = jit.script(dyn_branch)
ok("dyn if passthrough equal", f3(5) == 1 and f3(-5) == -1, tostring(f3(5)))

-- (4) out-of-subset construct -> error with the design-doc format
--     paddle.jit.script: <file>:<line>: <message>
local function bad_generic_for(x)
   local acc = 0
   for k, v in pairs(x) do
      acc = acc + v
   end
   return acc
end
local okerr, emsg = pcall(jit.script, bad_generic_for)
ok("generic-for rejected", not okerr, tostring(emsg))
ok("error names paddle.jit.script", okerr or tostring(emsg):find("paddle.jit.script", 1, true) ~= nil,
   tostring(emsg))
ok("error has a line number", okerr or tostring(emsg):find(":%d+:") ~= nil, tostring(emsg))
ok("error mentions 泛型 for", okerr or tostring(emsg):find("泛型 for", 1, true) ~= nil,
   tostring(emsg))

-- (5) goto is rejected too (C3 + subset).
local function bad_goto(x)
   if x then
      goto done
   end
   ::done::
   return x
end
local okg, gmsg = pcall(jit.script, bad_goto)
ok("goto rejected", not okg and tostring(gmsg):find("goto", 1, true) ~= nil,
   tostring(gmsg))

print(("script: %d checks, %d fail"):format(npass + nfail, nfail))
if nfail == 0 then
   print("SCRIPT_SMOKE PASS")
end
