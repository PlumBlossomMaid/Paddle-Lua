-- Example: paddle.nn.Softmax2D
local paddle = require "paddle"
local nn = paddle.nn

local layer = nn.Softmax2D{}             -- along the channel dim (4-D input)
local x = paddle.full{ {1, 2, 2, 2}, 1.0 }
print(layer(x):shape())                  -- paddle.Size({1, 2, 2, 2})
