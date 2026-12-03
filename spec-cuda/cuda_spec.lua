-- busted port of tools/smoke/cuda_smoke.lua.
-- CUDA acceptance on the GPU build (build-test-cuda): CUDAPlace(0) value
-- semantics + repr, a GPU tensor through the generated _ops.ones place
-- param (device._to_core_place, creation.py:2118 shape/dtype only), GPU
-- add/matmul, default-device shape creation (arange/randn/linspace), and
-- layer params/buffers following the default device (BatchNorm2D running
-- stats / PReLU weight / the dropout_nd mask -- fixed 2026-11-28; BN
-- forward+backward+Adam closes the training loop).
--
-- Run via build-test/dl-deps/busted64_cuda.bat (CUDA-host LuaJIT + the
-- GPU build's paddle_core + nvcc env); a CPU host cannot load this build.

package.cpath = "./build-test-cuda/?.dll;" .. package.cpath

local ok, P = pcall(require, "paddle")
assert(ok, "require paddle: " .. tostring(P))

local core = require "paddle_core"
local dev = require "paddle.device"
local to_pd_dtype = require("paddle.dtype").to_pd_dtype
local core_ones = require("paddle._ops.ones").ones
local core_matmul = require("paddle._ops.matmul").matmul
local functional = require "paddle.nn.functional"

describe("paddle CUDA build (GPU build)", function()
  it("defaults the device to gpu:0 and reports the CUDA build", function()
    assert(P.device.get_device() == "gpu:0",
      "GPU build default device, got " .. P.device.get_device())
    assert(P.device.is_compiled_with_cuda() == true,
      "GPU build is_compiled_with_cuda")
  end)

  it("gives CUDAPlace(0) value semantics + repr", function()
    local gpu = P.CUDAPlace(0)
    assert(tostring(gpu) == "Place(gpu:0)",
      "CUDAPlace(0) repr, got " .. tostring(gpu))
    assert(gpu == P.CUDAPlace(0), "CUDAPlace(0) value eq")
    assert(gpu ~= P.CPUPlace(), "CUDAPlace(0) != CPUPlace()")
  end)

  it("runs GPU ones / add / matmul", function()
    local x = core_ones({2, 2}, to_pd_dtype("float32"),
                        dev._to_core_place(P.CUDAPlace(0)))
    local sx = tostring(x)
    assert(sx:match("gpu:0"), "x on gpu, repr=" .. sx)
    assert(sx:match("float32"), "x dtype float32")
    -- add scalar on GPU (number operand promotes)
    local y = x + 1
    assert(tostring(y):match("gpu:0"), "y (x+1) on gpu, repr=" .. tostring(y))
    assert(tostring(y):match("2"), "y value has 2 (ones+1)")
    -- matmul: ones * (ones+1) -> every entry 2*2 == 4
    local m = core_matmul(x, y, 0, 0)
    local sm = tostring(m)
    assert(sm:match("gpu:0"), "matmul on gpu, repr=" .. sm)
    assert(sm:match("4"), "matmul value has 4: " .. sm)
  end)

  it("lands default-device creation on gpu:0", function()
    -- IS_CUDA => get_device() == "gpu:0": shape-family creation lands on
    -- the default device without an explicit place (zeros/ones rule)
    assert(tostring(P.arange{ 4 }):find("gpu:0", 1, true),
      "arange on default device")
    assert(tostring(P.randn{ 2, 2 }):find("gpu:0", 1, true),
      "randn on default device")
    assert(tostring(P.linspace{ 0, 1, 4 }):find("gpu:0", 1, true),
      "linspace on default device")
  end)

  it("keeps layer params/buffers on the default device (BN+Adam loop)", function()
    -- BatchNorm weight/bias/running stats (nn/layers/norm.lua), PReLU
    -- weight (nn/layers/activation.lua) and the dropout_nd mask
    -- (nn/functional.lua) used to be hardcoded CPU (fixed 2026-11-28);
    -- ResNet18 on GPU needs them on gpu:0.
    local nn = P.nn
    local bn = nn.BatchNorm2D{ num_features = 3 }
    assert(tostring(bn.weight):find("gpu:0", 1, true),
      "bn.weight on default device: " .. tostring(bn.weight))
    assert(tostring(bn._mean):find("gpu:0", 1, true),
      "bn running mean on default device: " .. tostring(bn._mean))
    local xb = P.randn{ 2, 3, 8, 8 }
    local ob = bn(xb)
    assert(tostring(ob):find("gpu:0", 1, true),
      "bn forward on gpu: " .. tostring(ob):sub(1, 60))
    local loss = core.pd_op_sum(ob, {}, core.PD_DTYPE_UNDEFINED, 0)
    loss:backward()
    local adam = P.optimizer.Adam{ parameters = { bn.weight, bn.bias },
                                   learning_rate = 0.1 }
    adam:step()

    local prelu = nn.PReLU{ num_parameters = 1 }
    assert(tostring(prelu.weight):find("gpu:0", 1, true),
      "prelu.weight on default device: " .. tostring(prelu.weight))
    local op = prelu(P.randn{ 2, 3 })
    assert(tostring(op):find("gpu:0", 1, true), "prelu forward on gpu")

    local od = functional.dropout{ x = P.randn{ 4, 4 }, p = 0.5,
                                   axis = { 1 }, training = true }
    assert(tostring(od):find("gpu:0", 1, true),
      "dropout_nd mask follows input device: " .. tostring(od):sub(1, 60))
    -- Q-25: give the New-executor/GPU pools time to wind down before the
    -- process exits (an intermittent 0xC0000005 teardown race otherwise)
    local t0 = os.clock()
    while os.clock() - t0 < 0.5 do end
  end)
end)
