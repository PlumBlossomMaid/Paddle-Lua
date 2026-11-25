-- Example: paddle.io.RandomSampler
local paddle = require "paddle"
local io = paddle.io

local x = paddle.ones{ 4, 2 }
local ds = io.TensorDataset{ tensors = { x } }
local smp = io.RandomSampler{ dataset = ds, seed = 42 }
print(smp:len())                    -- 4
