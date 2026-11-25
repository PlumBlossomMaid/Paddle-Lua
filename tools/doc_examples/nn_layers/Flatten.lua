-- Example: paddle.nn.Flatten
local paddle = require "paddle"
local nn = paddle.nn

local layer = nn.Flatten{}             -- 默认展平到 2 维
local x = paddle.ones{ 2, 3, 4 }
print(layer(x):shape())                 -- {2, 12}
