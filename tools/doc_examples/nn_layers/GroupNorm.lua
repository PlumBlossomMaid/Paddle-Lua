-- Example: paddle.nn.GroupNorm
local paddle = require "paddle"
local nn = paddle.nn

local layer = nn.GroupNorm{ num_groups = 2, num_channels = 4 }
local x = paddle.full{ {2, 4}, 1.0 }
print(layer(x):shape())                     -- paddle.Size([2, 4])
