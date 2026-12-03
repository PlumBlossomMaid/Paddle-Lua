-- Example: paddle.io.BatchSampler
local paddle = require "paddle"
local io = paddle.io

local x = paddle.ones{ 6, 2 }
local ds = io.TensorDataset{ tensors = { x } }
local smp = io.SequenceSampler{ data_source = ds }
local bs = io.BatchSampler{ sampler = smp, batch_size = 2, drop_last = false }
print(bs:len())                          -- 3 batches
