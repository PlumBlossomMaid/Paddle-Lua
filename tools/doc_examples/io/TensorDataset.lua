-- Example: paddle.io.TensorDataset
local paddle = require "paddle"
local io = paddle.io

local x = paddle.ones{ 4, 2 }      -- features
local y = paddle.ones{ 4 }         -- labels (same size as the first dim)
local ds = io.TensorDataset{ tensors = { x, y } }
print(#ds)                          -- 4
