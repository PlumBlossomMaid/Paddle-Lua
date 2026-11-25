-- Example: paddle.nn.functional.dropout
local paddle = require "paddle"
local F = paddle.nn.functional

local x = paddle.full{ {2, 3}, 1.0 }
local y = F.dropout{ x = x, p = 0.0 }   -- p=0:不置零(示例确定性)
print(y:shape())                        -- {2, 3}
