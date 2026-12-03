-- Example: paddle.io.Subset
local paddle = require "paddle"
local io = paddle.io

local x = paddle.ones{ 8, 2 }
local ds = io.TensorDataset{ tensors = { x } }
-- indices are 1-based (C4)
local sub = io.Subset{ dataset = ds, indices = { 1, 3, 5 } }
print(#sub)                          -- 3
