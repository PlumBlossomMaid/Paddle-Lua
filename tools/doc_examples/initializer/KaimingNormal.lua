-- Example: paddle.nn.initializer.KaimingNormal
local paddle = require "paddle"
local nn = paddle.nn
local init = nn.initializer

local conv = nn.Conv2D{ in_channels = 3, out_channels = 8, kernel_size = 3,
                        weight_attr = init.KaimingNormal{} }
-- std = gain(relu) / sqrt(fan_in) = sqrt(2) / sqrt(27)
print("weight:", conv.weight:shape())
