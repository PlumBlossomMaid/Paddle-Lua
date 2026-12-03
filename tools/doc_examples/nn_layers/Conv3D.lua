-- Example: paddle.nn.Conv3D
local paddle = require "paddle"
local nn = paddle.nn

local conv = nn.Conv3D{ in_channels = 1, out_channels = 4, kernel_size = 3, padding = 1 }
local x = paddle.ones{ 1, 1, 4, 4, 4 }   -- [N, C, D, H, W]
print(conv(x):shape())                     -- paddle.Size([1, 4, 4, 4, 4])
