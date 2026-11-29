-- Example: paddle.nn.initializer.Normal
local paddle = require "paddle"
local nn = paddle.nn
local init = nn.initializer

local layer = nn.Linear{ in_features = 4, out_features = 4,
                         weight_attr = init.Normal{ mean = 0.0, std = 0.01 } }
print("weight:", layer.weight:shape())
