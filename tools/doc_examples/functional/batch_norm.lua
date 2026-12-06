-- Example: paddle.nn.functional.batch_norm
local paddle = require "paddle"
local F = paddle.nn.functional

local x = paddle.full{ {2, 3}, 1.0 }
local running_mean = paddle.zeros{ 3 }
local running_var = paddle.ones{ 3 }
local y = F.batch_norm{ x = x, running_mean = running_mean, running_var = running_var }
print(y:shape())                        -- paddle.Size({2, 3})
