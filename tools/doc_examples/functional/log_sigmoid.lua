-- Example: paddle.nn.functional.log_sigmoid
local paddle = require "paddle"
local F = paddle.nn.functional

local x = paddle.full{ {2, 2}, 1.0 }   -- 正数输入,避免 log/sqrt 类域问题
local y = F.log_sigmoid(x)                       -- 或表调用 F.log_sigmoid{ x = x }
print(y:shape())                        -- {2, 2}
