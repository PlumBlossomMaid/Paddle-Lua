-- Example: paddle.nn.Conv2D
local paddle = require "paddle"
local nn = paddle.nn

local conv = nn.Conv2D{ in_channels = 1, out_channels = 4, kernel_size = 3, padding = 1 }
local x = paddle.ones{ 1, 1, 8, 8 }     -- [N, C, H, W]
local y = conv(x)
print(y:shape())                         -- paddle.Size([1, 4, 8, 8])
