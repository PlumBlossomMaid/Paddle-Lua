-- Example: paddle.io.DataLoader
local paddle = require "paddle"
local io = paddle.io

local x = paddle.ones{ 4, 2 }
local y = paddle.ones{ 4 }
local ds = io.TensorDataset{ tensors = { x, y } }
local dl = io.DataLoader{ dataset = ds, batch_size = 2, shuffle = false }

-- iter() returns (batch_no, batch)
local n = 0
for _, batch in dl:iter() do
  n = n + 1
end
print(n)                           -- 2 batches
