-- busted port of tools/smoke/to_static_smoke.lua.
-- paddle.jit.to_static (P18 script mode entry, 18-script.md): the full
-- pipeline wired together -- source contract -> parse -> subset check ->
-- transform (constant-loop expansion) -> printer -> load. The functions
-- under test must live in a FILE (the contract reads their source from
-- disk via debug.getinfo), which a spec file satisfies.

-- runtime spec: locate paddle_core.dll (the runner may also export LUA_CPATH)
package.cpath = "./build-test/?.dll;" .. package.cpath

local core = require "paddle_core"
core.init()
require "paddle.tensor"
local paddle = require "paddle"
local jit = paddle.jit

local CPU = core.pd_place_new(core.PD_PLACE_CPU, 0)
local function tfull(shape, v)
  return core.pd_op_full(shape, v, core.PD_DTYPE_FLOAT32, CPU)
end

-- constant-trip numeric for the transform can unroll
local function const_loop(x)
   local acc = 0
   for i = 1, 5 do
      acc = acc + i * x
   end
   return acc
end

local function plain(x)
   return x * 3 + 1
end

-- runtime-dependent control flow is in-subset; it passes through
local function dyn_branch(x)
   if x > 0 then
      return 1
   end
   return -1
end

local function bad_generic_for(x)
   local acc = 0
   for k, v in pairs(x) do
      acc = acc + v
   end
   return acc
end

local function bad_goto(x)
   if x then
      goto done
   end
   ::done::
   return x
end

local function loop_fwd(x)
   local acc = x
   for i = 1, 3 do
      acc = acc * 2 + 1
   end
   return acc
end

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

describe("paddle.jit.to_static", function()
  it("scripts a constant-loop function, semantically equal", function()
    local f = jit.to_static(const_loop)
    assert(type(f) == "function", "to_static returns a function")
    for _, x in ipairs({ 0, 1, 3, -2, 0.5 }) do
      assert(const_loop(x) == f(x),
             ("const_loop(%s) mismatch"):format(tostring(x)))
    end
  end)

  it("scripts a loop-free function (no-op transform)", function()
    local f2 = jit.to_static(plain)
    assert(f2(4) == plain(4) and f2(-1) == plain(-1),
           "loop-free script equal")
  end)

  it("passes runtime-dependent control flow through", function()
    local f3 = jit.to_static(dyn_branch)
    assert(f3(5) == 1 and f3(-5) == -1, "dyn if passthrough equal")
  end)

  it("rejects out-of-subset constructs with the design-doc error", function()
    local okerr, emsg = pcall(jit.to_static, bad_generic_for)
    assert(not okerr, "generic-for rejected")
    assert(tostring(emsg):find("paddle.jit.to_static", 1, true) ~= nil,
           "error names paddle.jit.to_static: " .. tostring(emsg))
    assert(tostring(emsg):find(":%d+:") ~= nil,
           "error has a line number: " .. tostring(emsg))
    assert(tostring(emsg):find("generic for", 1, true) ~= nil,
           "error mentions generic for: " .. tostring(emsg))
    -- the prefix must appear exactly ONCE (a regression produced a double)
    local _, nfix = tostring(emsg):gsub("paddle%.jit%.to_static:", "")
    assert(nfix == 1, "no double prefix (got " .. nfix .. ")")
    assert(tostring(emsg):find("hint:", 1, true) ~= nil,
           "error carries a hint: line: " .. tostring(emsg))
    assert(tostring(emsg):find("numeric for", 1, true) ~= nil,
           "hint names the actionable fix (numeric for): " .. tostring(emsg))
    -- goto is rejected too (C3 + subset)
    local okg, gmsg = pcall(jit.to_static, bad_goto)
    assert(not okg and tostring(gmsg):find("goto", 1, true) ~= nil,
           "goto rejected: " .. tostring(gmsg))
  end)

  it("end-to-end script -> trace on fresh inputs", function()
    -- scripted(fn) must equal fn on Tensors (compare via item(); __eq is
    -- deliberately not bound, tensor.lua:597-599)
    local scripted_fn = jit.to_static(loop_fwd)
    for i = 1, 4 do
      local a = scripted_fn(tfull({2, 2}, 1.0 * i))
      local b = loop_fwd(tfull({2, 2}, 1.0 * i))
      for k = 1, 4 do
        assert(math.abs(a:item(k) - b:item(k)) < 1e-6,
               "scripted forward equal on tensors")
      end
    end
    -- script -> trace -> traced(x2) == eager(x2) on FRESH inputs
    local t = jit.trace(scripted_fn, tfull({2, 2}, 1.0))
    local x2 = tfull({2, 2}, 2.5)
    local eager2 = loop_fwd(x2)
    local got2 = t(x2)
    assert(got2 ~= nil and got2:numel() == eager2:numel(),
           "trace output shape matches eager")
    for k = 1, eager2:numel() do
      assert(math.abs(got2:item(k) - eager2:item(k)) < 1e-6,
             "script -> trace produces a correct graph")
    end
  end)

  it("semantic matrix: each case compiled something and is equal", function()
    for mi = 1, #MATRIX do
      local m = MATRIX[mi]
      local compiled, report = jit.to_static(m.fn)
      assert(#report.expanded + #report.eliminated > 0,
             m.name .. " compiled something (expanded="
             .. #report.expanded .. " eliminated=" .. #report.eliminated .. ")")
      for v = 1, 3 do
        local a = compiled(tfull({2, 2}, 1.0 * v))
        local b = m.fn(tfull({2, 2}, 1.0 * v))
        assert(a ~= nil and a:numel() == b:numel(),
               m.name .. " output shape")
        for k = 1, b:numel() do
          assert(math.abs(a:item(k) - b:item(k)) < 1e-6,
                 m.name .. " equal on fresh tensors")
        end
      end
    end
  end)

  it("a matrix case traced replays on a fresh input", function()
    local mixed_traced = jit.trace(jit.to_static(m_for_if),
                                   tfull({2, 2}, 1.0))
    local mx2 = tfull({2, 2}, 4.0)
    local meager = m_for_if(mx2)
    local mgot = mixed_traced(mx2)
    assert(mgot ~= nil and mgot:numel() == meager:numel(),
           "traced matrix output shape")
    for k = 1, meager:numel() do
      assert(math.abs(mgot:item(k) - meager:item(k)) < 1e-6,
             "matrix case -> trace replays on fresh input")
    end
  end)
end)
