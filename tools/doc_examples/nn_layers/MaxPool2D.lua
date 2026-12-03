-- Example: paddle.nn.MaxPool2D
local paddle = require "paddle"
local nn = paddle.nn

local pool = nn.MaxPool2D{ kernel_size = 2 }
local x = paddle.ones{ 1, 1, 4, 4 }
local y = pool(x)
print(y:shape())                         -- paddle.Size([1, 1, 2, 2])
