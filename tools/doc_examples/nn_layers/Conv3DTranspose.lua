-- Example: paddle.nn.Conv3DTranspose
local paddle = require "paddle"
local nn = paddle.nn

local conv = nn.Conv3DTranspose{ in_channels = 2, out_channels = 4, kernel_size = 3, padding = 1 }
local x = paddle.ones{ 1, 2, 4, 4, 4 }
print(conv(x):shape())                      -- paddle.Size({1, 4, 4, 4, 4})
