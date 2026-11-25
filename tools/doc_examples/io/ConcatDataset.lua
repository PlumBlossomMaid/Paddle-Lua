-- Example: paddle.io.ConcatDataset
local paddle = require "paddle"
local io = paddle.io

local x1 = paddle.ones{ 2, 2 }
local x2 = paddle.ones{ 3, 2 }
local d1 = io.TensorDataset{ tensors = { x1 } }
local d2 = io.TensorDataset{ tensors = { x2 } }
local ds = io.ConcatDataset{ datasets = { d1, d2 } }
print(#ds)                               -- 5
