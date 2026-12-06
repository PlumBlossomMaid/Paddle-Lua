-- Example: paddle.nn.Dropout3D
local paddle = require "paddle"
local nn = paddle.nn

local layer = nn.Dropout3D{ p = 0.0 }
local x = paddle.ones{ 2, 2, 2, 2, 2 }
print(layer(x):shape())                     -- paddle.Size({2, 2, 2, 2, 2})
