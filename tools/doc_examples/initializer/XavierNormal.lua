-- Example: paddle.nn.initializer.XavierNormal
local paddle = require "paddle"
local nn = paddle.nn
local init = nn.initializer

local layer = nn.Linear{ in_features = 8, out_features = 8,
                         weight_attr = init.XavierNormal{} }
-- std = gain * sqrt(2 / (fan_in + fan_out)) = sqrt(2/16)
print("weight:", layer.weight:shape())
