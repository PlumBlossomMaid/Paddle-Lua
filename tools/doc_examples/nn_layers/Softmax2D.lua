-- Example: paddle.nn.Softmax2D
local paddle = require "paddle"
local nn = paddle.nn

local layer = nn.Softmax2D{}             -- 沿通道维(4-D 输入)
local x = paddle.full{ {1, 2, 2, 2}, 1.0 }
print(layer(x):shape())                  -- {1, 2, 2, 2}
