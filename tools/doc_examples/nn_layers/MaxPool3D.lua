-- Example: paddle.nn.MaxPool3D
local paddle = require "paddle"
local nn = paddle.nn

local layer = nn.MaxPool3D{ kernel_size = 2 }
local x = paddle.ones{ 1, 1, 4, 4, 4 }
print(layer(x):shape())                   -- paddle.Size({1, 1, 2, 2, 2})
