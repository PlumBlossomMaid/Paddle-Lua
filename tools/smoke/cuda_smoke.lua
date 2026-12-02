-- tools/smoke/cuda_smoke.lua
-- Measured on the GPU build of libpaddle: CUDAPlace(0) tensor + GPU kernel (ones -> add -> matmul).
-- paddle.ones only takes shape/dtype (matches upstream creation.py:2118); building a GPU tensor
-- goes through the generated _ops.ones 3rd param place (LuaPlace handle, converted by device._to_core_place).
-- Run: PATH=<cuda+cudnn dll dirs>;$PATH luajit tools/smoke/cuda_smoke.lua
-- Lua 5.1 / LuaJIT compatible (C3).

package.cpath = "./build-test-cuda/?.dll;" .. package.cpath
package.path = "./lua/?.lua;./lua/?/init.lua;" .. package.path

local ok, P = pcall(require, "paddle")
assert(ok, "require paddle: " .. tostring(P))

local paddle_core = require "paddle_core"
local dev = require "paddle.device"
local to_pd_dtype = require("paddle.dtype").to_pd_dtype
local core_ones = require("paddle._ops.ones").ones
local core_matmul = require("paddle._ops.matmul").matmul

-- ---- default device must be gpu:0 on the GPU build -------------------
assert(P.device.get_device() == "gpu:0",
  "GPU build default device, got " .. P.device.get_device())
assert(P.device.is_compiled_with_cuda() == true,
  "GPU build is_compiled_with_cuda")

-- ---- CUDAPlace(0): value semantics + repr ----------------------------
local gpu = P.CUDAPlace(0)
assert(tostring(gpu) == "Place(gpu:0)",
  "CUDAPlace(0) repr, got " .. tostring(gpu))
assert(gpu == P.CUDAPlace(0), "CUDAPlace(0) value eq")
assert(gpu ~= P.CPUPlace(), "CUDAPlace(0) != CPUPlace()")

-- ---- GPU tensor: ones via generated place param ---------------------
local x = core_ones({2, 2}, to_pd_dtype("float32"), dev._to_core_place(gpu))
local sx = tostring(x)
assert(sx:match("gpu:0"), "x on gpu, repr=" .. sx)
assert(sx:match("float32"), "x dtype float32")

-- ---- add scalar on GPU (number operand promotes, bd9dadf) -----------
local y = x + 1
assert(tostring(y):match("gpu:0"), "y (x+1) on gpu, repr=" .. tostring(y))
assert(tostring(y):match("2"), "y value has 2 (ones+1)")

-- ---- matmul on GPU --------------------------------------------------
-- x=ones(2,2), y=ones+1=2 -> matmul(x,y)[i][j] = sum_k 1*2 = 2*2 = 4
local m = core_matmul(x, y, 0, 0)
local sm = tostring(m)
assert(sm:match("gpu:0"), "matmul on gpu, repr=" .. sm)
assert(sm:match("4"), "matmul value has 4: " .. sm)

-- ---- default-device creation (top_ops 2nd batch on GPU build) -------
-- IS_CUDA => get_device() == "gpu:0": shape-family creation must land on
-- the default device without an explicit place (same rule as zeros/ones).
local ar = P.arange{ 4 }
assert(tostring(ar):find("gpu:0", 1, true),
  "arange on default device: " .. tostring(ar):sub(1, 60))
local rn = P.randn{ 2, 2 }
assert(tostring(rn):find("gpu:0", 1, true),
  "randn on default device: " .. tostring(rn):sub(1, 60))
local ls = P.linspace{ 0, 1, 4 }
assert(tostring(ls):find("gpu:0", 1, true),
  "linspace on default device: " .. tostring(ls):sub(1, 60))

-- ---- layer params/buffers follow the default device ------------------
-- BatchNorm weight/bias/running stats (nn/layers/norm.lua), PReLU weight
-- (nn/layers/activation.lua) and the dropout_nd mask (nn/functional.lua)
-- used to be hardcoded CPU (fixed 2026-11-28); ResNet18 on GPU needs
-- them on gpu:0. BN forward + backward + Adam step closes the loop.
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
local loss = paddle_core.pd_op_sum(ob, {}, paddle_core.PD_DTYPE_UNDEFINED, 0)
loss:backward()
local adam = P.optimizer.Adam{ parameters = { bn.weight, bn.bias },
                                learning_rate = 0.1 }
adam:step()

local prelu = nn.PReLU{ num_parameters = 1 }
assert(tostring(prelu.weight):find("gpu:0", 1, true),
  "prelu.weight on default device: " .. tostring(prelu.weight))
local op = prelu(P.randn{ 2, 3 })
assert(tostring(op):find("gpu:0", 1, true), "prelu forward on gpu")

local functional = require "paddle.nn.functional"
local od = functional.dropout{ x = P.randn{ 4, 4 }, p = 0.5,
                               axis = { 1 }, training = true }
assert(tostring(od):find("gpu:0", 1, true),
  "dropout_nd mask follows input device: " .. tostring(od):sub(1, 60))

print("CUDA_SMOKE PASS: GPU ones/add/matmul verified")
print("CUDA_SMOKE PASS: BN/PReLU/dropout params follow the default device")
print(sx)
print(sm)
