-- Example: paddle.io.SequenceSampler
local paddle = require "paddle"
local io = paddle.io

local x = paddle.ones{ 4, 2 }
local ds = io.TensorDataset{ tensors = { x } }
local smp = io.SequenceSampler{ data_source = ds }
print(smp:len())                    -- 4 (sequential sampling 1..4)
