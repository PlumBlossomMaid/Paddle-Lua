-- Example: paddle.nn.Conv1D
local paddle = require "paddle"
local nn = paddle.nn

local conv = nn.Conv1D{ in_channels = 1, out_channels = 4, kernel_size = 3, padding = 1 }
local x = paddle.ones{ 1, 1, 8 }     -- [N, C, L]
print(conv(x):shape())                -- paddle.Size([1, 4, 8])
