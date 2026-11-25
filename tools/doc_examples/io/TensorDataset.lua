-- Example: paddle.io.TensorDataset
local paddle = require "paddle"
local io = paddle.io

local x = paddle.ones{ 4, 2 }      -- 特征
local y = paddle.ones{ 4 }         -- 标签(同第一维大小)
local ds = io.TensorDataset{ tensors = { x, y } }
print(#ds)                          -- 4
