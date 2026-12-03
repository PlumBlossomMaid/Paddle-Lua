-- Example: paddle.nn.initializer.TruncatedNormal
local paddle = require "paddle"
local nn = paddle.nn
local init = nn.initializer

local w = paddle.zeros{ 4, 4 }
init.TruncatedNormal{ mean = 0.0, std = 0.5, a = -1.0, b = 1.0 }(w)
-- truncation keeps the value range
print("element inside [-1,1]:", math.abs(w:item(1)) <= 1.0)
