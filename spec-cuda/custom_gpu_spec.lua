-- busted port of tools/smoke/custom_gpu_smoke.lua.
-- P16 CUDA acceptance (16-cpp-extension.md acceptance item 3): the
-- official demo_ci custom_relu **.cc + .cu, zero changes**, compiled and
-- loaded by nvcc, running on a GPU tensor:
--   1. forward dispatches x.is_gpu() -> relu_cuda_forward (GPU kernel)
--   2. eager backward -> PD_BUILD_GRAD_OP backward kernel
-- Needs the GPU host (build-test-cuda/luajit.exe reports gpu:0) + the CUDA
-- toolkit on PATH + PADDLE_BUILD_DIR/PADDLE_LUA_BUILD (the extension
-- loader) -- run via build-test/dl-deps/busted64_cuda.bat. The compiled
-- extension is hash-cached in build-test-cuda (fast on re-runs).

package.cpath = "./build-test-cuda/?.dll;" .. package.cpath

local core = require "paddle_core"
core.init()
require "paddle.tensor"
local paddle = require "paddle"

local function setgrad(t)
  t:set_stop_gradient(false)
  return t
end

local function f32_at(s, idx)
  local b1, b2, b3, b4 = s:byte(idx, idx + 3)
  local bits = b1 + b2 * 256 + b3 * 65536 + b4 * 16777216
  local sign = bits >= 2147483648 and 1 or 0
  local exp = math.floor(bits / 8388608) % 256
  local mant = bits % 8388608
  if exp == 0 then return 0.0 end
  if exp == 255 then return math.huge end
  local v = (1 + mant / 8388608) * 2 ^ (exp - 127)
  return sign == 1 and -v or v
end

describe("custom_relu on GPU (P16 CUDA acceptance)", function()
  it("dispatches the GPU forward kernel and the GPU backward kernel",
     function()
    paddle.device.set_device("gpu")
    assert(paddle.device.get_device() == "gpu:0",
           "needs the CUDA build host (build-test-cuda/luajit.exe)")

    local OFFICIAL = "E:/code/Paddle/paddle/fluid/inference/api/demo_ci/"
    local ops = paddle.utils.cpp_extension.load{
      name = "cpp_ext_relu_gpu",
      sources = { OFFICIAL .. "custom_relu_op.cc",
                  OFFICIAL .. "custom_relu_op.cu" },
    }
    assert(type(ops.custom_relu) == "function", "custom_relu not registered")

    local CUDA = core.pd_place_new(core.PD_PLACE_CUDA, 0)
    local ZERO = string.char(0, 0, 0, 0)
    local HALF = string.char(0, 0, 0, 0x3f)   -- 0.5 = 0x3f000000 LE

    -- ---- 1. forward dispatches to the GPU kernel ----
    -- setgrad first: full products default stop_gradient=true (Q-28), no
    -- autograd graph -> grad() dies in unsafe_autograd_meta (utils.cc:119)
    local x1 = setgrad(paddle.full{ {2, 3}, -1.0 })
    local y1 = ops.custom_relu(x1)
    assert(type(y1) == "userdata", "forward returns a Tensor")
    assert(tostring(y1):find("gpu:0", 1, true),
           "y1 lands on gpu:0 (kernel honored the input place): "
             .. tostring(y1))
    assert(y1:to_host_bytes():sub(1, 4) == ZERO, "relu_gpu(-1) == 0")
    local x2 = setgrad(paddle.full{ {2, 3}, 0.5 })
    local y2 = ops.custom_relu(x2)
    assert(y2:to_host_bytes():sub(1, 4) == HALF, "relu_gpu(0.5) == 0.5")
    assert(tostring(y2):find("gpu:0", 1, true), "y2 on gpu:0")

    -- ---- 2. eager backward -> GPU backward kernel ----
    local seed = core.pd_op_full({ 2, 3 }, 1.0, core.PD_DTYPE_FLOAT32, CUDA)
    local g1 = paddle.autograd.grad{ outputs = y1, inputs = { x1 },
                                     grad_outputs = seed }
    assert(type(g1) == "table" and #g1 == 1, "grad returns 1 grad")
    local g1b = g1[1]:to_host_bytes()
    -- relu(-1)=0 -> mask 0 -> gX all 0
    for i = 1, 6 do
      local v = f32_at(g1b, (i - 1) * 4 + 1)
      assert(v == 0, ("gX_relu(-1)[%d] == 0 (got %g)"):format(i, v))
    end
    local g2 = paddle.autograd.grad{ outputs = y2, inputs = { x2 },
                                     grad_outputs = seed }
    assert(type(g2) == "table" and #g2 == 1, "grad returns 1 grad")
    local g2b = g2[1]:to_host_bytes()
    for i = 1, 6 do
      local v = f32_at(g2b, (i - 1) * 4 + 1)
      assert(math.abs(v - 1) < 1e-5,
             ("gX_relu(0.5)[%d] == 1 (got %g)"):format(i, v))
    end
    -- Q-25: let the GPU executor pools wind down before the process exits
    local t0 = os.clock()
    while os.clock() - t0 < 0.5 do end
  end)
end)
