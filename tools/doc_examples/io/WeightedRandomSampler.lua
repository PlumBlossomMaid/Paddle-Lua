-- Example: paddle.io.WeightedRandomSampler
local paddle = require "paddle"
local io = paddle.io

local x = paddle.ones{ 4, 2 }
local ds = io.TensorDataset{ tensors = { x } }
local smp = io.WeightedRandomSampler{ weights = { 1, 1, 1, 1 },
                                      num_samples = 4, seed = 42 }
print(smp:len())                         -- 4
