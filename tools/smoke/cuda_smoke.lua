-- tools/smoke/cuda_smoke.lua
-- GPU 版 libpaddle 实测: CUDAPlace(0) tensor + GPU kernel (ones -> add -> matmul).
-- paddle.ones 只收 shape/dtype（与上游 creation.py:2118 一致），建 GPU tensor
-- 走生成物 _ops.ones 的第 3 参 place（LuaPlace handle，经 device._to_core_place 转换）。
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

print("CUDA_SMOKE PASS: GPU ones/add/matmul verified")
print(sx)
print(sm)
