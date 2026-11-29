-- Example: paddle.nn.initializer.Constant
local paddle = require "paddle"
local nn = paddle.nn
local init = nn.initializer

local layer = nn.Linear{ in_features = 2, out_features = 3,
                         weight_attr = init.Constant{ value = 0.5 },
                         bias_attr = init.Constant{ value = 0.1 } }
print("weight[1]:", layer.weight:item(1))
print("bias[1]  :", layer.bias:item(1))
