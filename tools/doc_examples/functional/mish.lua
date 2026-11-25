-- Example: paddle.nn.functional.mish
local paddle = require "paddle"
local F = paddle.nn.functional

local x = paddle.full{ {2, 2}, 1.0 }   -- 正数输入,避免 log/sqrt 类域问题
local y = F.mish(x)                       -- 或表调用 F.mish{ x = x }
print(y:shape())                        -- {2, 2}
