-- Example: paddle.nn.initializer.Uniform
local paddle = require "paddle"
local init = paddle.nn.initializer

local w = paddle.zeros{ 3, 3 }
init.Uniform{ low = -0.1, high = 0.1 }(w)
print("element inside [-0.1,0.1]:", math.abs(w:item(1)) <= 0.1)
