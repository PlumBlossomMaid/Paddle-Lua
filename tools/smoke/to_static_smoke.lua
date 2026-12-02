-- paddle.jit.to_static smoke (P18 script mode entry, plan/modules/18-script.md).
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
local f = jit.to_static(const_loop)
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
local f2 = jit.to_static(plain)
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
local f3 = jit.to_static(dyn_branch)
ok("dyn if passthrough equal", f3(5) == 1 and f3(-5) == -1, tostring(f3(5)))

-- (4) out-of-subset construct -> error with the design-doc format
--     paddle.jit.to_static: <file>:<line>: <message>
local function bad_generic_for(x)
   local acc = 0
   for k, v in pairs(x) do
      acc = acc + v
   end
   return acc
end
local okerr, emsg = pcall(jit.to_static, bad_generic_for)
ok("generic-for rejected", not okerr, tostring(emsg))
ok("error names paddle.jit.to_static", okerr or tostring(emsg):find("paddle.jit.to_static", 1, true) ~= nil,
   tostring(emsg))
ok("error has a line number", okerr or tostring(emsg):find(":%d+:") ~= nil, tostring(emsg))
ok("error mentions generic for", okerr or tostring(emsg):find("generic for", 1, true) ~= nil,
   tostring(emsg))
-- the hint must surface on its own hint: line (design-doc sec.3.1), and the
-- paddle.jit.to_static: prefix must appear exactly ONCE (a regression where
-- both the subset checker and the caller prefixed it produced a double)
local _, nfix = tostring(emsg):gsub("paddle%.jit%.to_static:", "")
ok("error has no double prefix", okerr or nfix == 1, tostring(nfix))
ok("error carries a hint: line",
   okerr or tostring(emsg):find("hint:", 1, true) ~= nil, tostring(emsg))
ok("hint names the actionable fix (numeric for)",
   okerr or tostring(emsg):find("numeric for", 1, true) ~= nil, tostring(emsg))

-- (5) goto is rejected too (C3 + subset).
local function bad_goto(x)
   if x then
      goto done
   end
   ::done::
   return x
end
local okg, gmsg = pcall(jit.to_static, bad_goto)
ok("goto rejected", not okg and tostring(gmsg):find("goto", 1, true) ~= nil,
   tostring(gmsg))

-- (6) END-TO-END script -> trace: the loop goal is to "produce a traceable
-- graph". A forward with a constant-trip numeric for is scripted (unrolled),
-- traced (recorded into a pir::Program), and traced(x2) must equal eager(x2)
-- on FRESH inputs (not the example used for the recording run).
local core = require "paddle_core"
core.init()
local CPU = core.pd_place_new(core.PD_PLACE_CPU, 0)
local function tfull(shape, v)
   return core.pd_op_full(shape, v, core.PD_DTYPE_FLOAT32, CPU)
end

local function loop_fwd(x)
   local acc = x
   for i = 1, 3 do
      acc = acc * 2 + 1
   end
   return acc
end

-- scripted(fn) must equal fn on Tensors (compare via item(); __eq is
-- deliberately not bound -- tensor.lua:597-599).
local scripted_fn = jit.to_static(loop_fwd)
local sequal = true
for i = 1, 4 do
   local a, b = scripted_fn(tfull({2, 2}, 1.0 * i)), loop_fwd(tfull({2, 2}, 1.0 * i))
   for k = 1, 4 do
      if math.abs(a:item(k) - b:item(k)) > 1e-6 then
         sequal = false
      end
   end
end
ok("scripted forward equal on tensors", sequal)

-- script -> trace -> traced(x2) == eager(x2) on fresh inputs
local t = jit.trace(scripted_fn, tfull({2, 2}, 1.0))
local x2 = tfull({2, 2}, 2.5)
local eager2 = loop_fwd(x2)
local got2 = t(x2)
local tequal = got2 ~= nil and got2:numel() == eager2:numel()
if tequal then
   for k = 1, eager2:numel() do
      if math.abs(got2:item(k) - eager2:item(k)) > 1e-6 then
         tequal = false
      end
   end
end
ok("script -> trace produces a correct graph", tequal,
   "eager2[1]=" .. tostring(eager2:item(1)) .. " got2[1]="
   .. tostring(got2 and got2:item(1)))

-- (7) systematic semantic matrix on Tensors (loop task #2): nested constant
-- for / if / repeat combinations, each to_static'd and compared element-wise
-- against the eager original on FRESH tensors. Each case also asserts the
-- transform actually COMPILED something (report non-empty) -- a silent
-- passthrough must not pass. The eager fns are defined in THIS file so the
-- source contract (file-based, contract.verify) can read them.
local function m_for_if(x)
   local acc = x
   for i = 1, 3 do
      if 1 < 2 then
         acc = acc + i
      end
   end
   return acc
end
local function m_if_guard_for(x)
   local acc = x
   if 2 > 1 then
      for i = 1, 2 do
         acc = acc * 2
      end
   end
   return acc
end
local function m_repeat_in_for(x)
   local acc = x
   for i = 1, 3 do
      repeat
         acc = acc + i
      until true
   end
   return acc
end
local function m_dead_while_const_if(x)
   local acc = x
   while false do
      acc = acc + 999
   end
   if 3 > 2 then
      acc = acc + 7
   end
   return acc
end
local function m_nested_for(x)
   local acc = x
   for i = 1, 2 do
      for j = 1, 2 do
         acc = acc + i * j
      end
   end
   return acc
end

local MATRIX = {
   { name = "T for + const-if",        fn = m_for_if },
   { name = "T const-if guard + for",  fn = m_if_guard_for },
   { name = "T repeat inside for",     fn = m_repeat_in_for },
   { name = "T dead-while + const-if", fn = m_dead_while_const_if },
   { name = "T two-level nested for",  fn = m_nested_for },
}
for mi = 1, #MATRIX do
   local m = MATRIX[mi]
   local compiled, report = jit.to_static(m.fn)
   ok(m.name .. " compiled something",
      #report.expanded + #report.eliminated > 0,
      "expanded=" .. #report.expanded .. " eliminated=" .. #report.eliminated)
   local eq = true
   for v = 1, 3 do
      local a = compiled(tfull({2, 2}, 1.0 * v))
      local b = m.fn(tfull({2, 2}, 1.0 * v))
      if a == nil or a:numel() ~= b:numel() then
         eq = false
      else
         for k = 1, b:numel() do
            if math.abs(a:item(k) - b:item(k)) > 1e-6 then
               eq = false
            end
         end
      end
   end
   ok(m.name .. " equal on fresh tensors", eq)
end

-- one mixed matrix case traced on a fresh input (the loop goal again)
local mixed_traced = jit.trace(jit.to_static(m_for_if), tfull({2, 2}, 1.0))
local mx2 = tfull({2, 2}, 4.0)
local meager = m_for_if(mx2)
local mgot = mixed_traced(mx2)
local meq = mgot ~= nil and mgot:numel() == meager:numel()
if meq then
   for k = 1, meager:numel() do
      if math.abs(mgot:item(k) - meager:item(k)) > 1e-6 then
         meq = false
      end
   end
end
ok("matrix case -> trace replays on fresh input", meq)

print(("to_static: %d checks, %d fail"):format(npass + nfail, nfail))
if nfail == 0 then
   print("TO_STATIC_SMOKE PASS")
end
