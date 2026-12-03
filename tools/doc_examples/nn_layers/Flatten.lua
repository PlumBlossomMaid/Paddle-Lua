-- Example: paddle.nn.Flatten
local paddle = require "paddle"
local nn = paddle.nn

local layer = nn.Flatten{}             -- flatten to 2-D by default
local x = paddle.ones{ 2, 3, 4 }
print(layer(x):shape())                 -- paddle.Size([2, 12])
