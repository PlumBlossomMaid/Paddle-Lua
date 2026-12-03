-- Example: paddle.nn.initializer.Assign
local paddle = require "paddle"
local nn = paddle.nn
local init = nn.initializer

-- takes a number or a Tensor (both validated against the parameter shape)
local w = paddle.full{ { 2, 2 }, 7.0 }
local layer = nn.Linear{ in_features = 2, out_features = 2,
                         weight_attr = init.Assign{ value = w },
                         bias_attr = init.Assign{ value = 0.25 } }
print("weight[1]:", layer.weight:item(1))
print("bias[1]  :", layer.bias:item(1))
