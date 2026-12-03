-- Example: paddle.nn.Dropout
local paddle = require "paddle"
local nn = paddle.nn

local layer = nn.Dropout{ p = 0.0 }   -- p=0: no zeroing (deterministic example)
local x = paddle.ones{ 2, 3 }
print(layer(x):shape())                -- paddle.Size([2, 3])
