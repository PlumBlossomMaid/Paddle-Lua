-- Example: paddle.io.DataLoader
local paddle = require "paddle"
local io = paddle.io

local x = paddle.ones{ 4, 2 }
local y = paddle.ones{ 4 }
local ds = io.TensorDataset{ tensors = { x, y } }
local dl = io.DataLoader{ dataset = ds, batch_size = 2, shuffle = false }

-- iter() 返回 (batch_no, batch) 双值
local n = 0
for _, batch in dl:iter() do
  n = n + 1
end
print(n)                           -- 2 个 batch
