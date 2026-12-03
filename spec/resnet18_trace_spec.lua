-- busted port of tools/smoke/resnet18_trace_smoke.lua.
-- P15 acceptance (15-to-static.md sec.5): trace a real ResNet18 (CIFAR
-- structure) -- (1) traced(x) == eager(x) bit for bit (eval mode,
-- inference semantics), (2) trace time < 10x forward, (3) save() output
-- + the Python paddle.jit.load readback asset written for the reference.
-- Invariant (inference first): the net must be traced in eval mode -- bn's
-- is_test is frozen at record time (run's is_test=true).
-- The original smoke carried a large block of DIAG prints; this spec
-- keeps only the assertions (the debug output was probe scaffolding).

-- runtime spec: locate paddle_core.dll (the runner may also export LUA_CPATH)
package.cpath = "./build-test/?.dll;" .. package.cpath

local core = require "paddle_core"
core.init()
require "paddle.tensor"
local paddle = require "paddle"
local nn = paddle.nn

local CPU = core.pd_place_new(core.PD_PLACE_CPU, 0)
local function full(shape, v)
  return core.pd_op_full(shape, v, core.PD_DTYPE_FLOAT32, CPU)
end

-- CIFAR ResNet18 + explicit fc init (same as examples/cifar10.lua)
local function build_net()
  local net = paddle.vision.models.resnet18{ num_classes = 10 }
  local old_g = core.has_grad()
  core.set_has_grad(false)
  for _, p in ipairs(net:parameters()) do
    local s = p:shape()
    if #s == 2 then
      core.pd_op_gaussian_inplace(p, 0.0, (2 / s[1]) ^ 0.5, 0)
    end
  end
  core.set_has_grad(old_g)
  net:eval()  -- bn inference semantics (is_test frozen at record time)
  return net
end

-- Q-25: let the New-executor pool wind down before an isolated process exit
local function settle(seconds)
  local t0 = os.clock()
  while os.clock() - t0 < seconds do end
end

describe("ResNet18 trace (P15 inference)", function()
  it("traces within 10x of a forward pass", function()
    local net = build_net()
    local x = full({ 2, 3, 32, 32 }, 0.5)
    local t0 = os.clock()
    for _ = 1, 10 do net(x) end
    local fwd_avg = (os.clock() - t0) / 10
    local t1 = os.clock()
    paddle.jit.trace(net, x)
    local trace_time = os.clock() - t1
    assert(trace_time < 10 * fwd_avg,
           ("trace %.3fs >= 10x forward %.3fs"):format(trace_time, fwd_avg))
  end)

  it("replays bit-for-bit and substitutes fresh inputs", function()
    local net = build_net()
    local x = full({ 2, 3, 32, 32 }, 0.5)
    local x2 = full({ 2, 3, 32, 32 }, 0.25)
    -- eager references computed BEFORE the trace (state unpolluted)
    local e_ref = net(x)
    local e2 = net(x2)
    local traced = paddle.jit.trace(net, x)
    local r = traced(x)
    assert(r:to_host_bytes() == e_ref:to_host_bytes(),
           "traced(x) != eager(x) bitwise")
    assert(type(r:item(1)) == "number", "traced output not a number")
    local r2 = traced(x2)
    assert(r2:to_host_bytes() == e2:to_host_bytes(),
           "traced(x2) != eager(x2) input substitution broken")
  end)

  it("save() writes the PIR artifact + the Python readback reference",
     function()
    local net = build_net()
    local x = full({ 2, 3, 32, 32 }, 0.5)
    local x2 = full({ 2, 3, 32, 32 }, 0.25)
    local e2 = net(x2)
    local traced = paddle.jit.trace(net, x)
    traced.save("build-test/resnet18_trace")
    local fjson = io.open("build-test/resnet18_trace.json", "rb")
    local fparams = io.open("build-test/resnet18_trace.pdiparams", "rb")
    assert(fjson ~= nil and fparams ~= nil,
           "save() did not write both files")
    if fjson then fjson:close() end
    if fparams then fparams:close() end
    local ref = io.open("build-test/resnet18_trace.out.bin", "wb")
    ref:write(traced(x2):to_host_bytes())
    ref:close()
    assert(e2:numel() == 20, "eager(x2) shape [2,10]")
    settle(0.3)  -- Q-25: let the executor pool wind down
  end)
end)
