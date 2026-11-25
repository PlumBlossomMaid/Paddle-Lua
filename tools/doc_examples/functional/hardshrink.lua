-- Example: paddle.nn.functional.hardshrink
local paddle = require "paddle"
local F = paddle.nn.functional

local x = paddle.full{ {2, 2}, 1.0 }   -- 正数输入,避免 log/sqrt 类域问题
local y = F.hardshrink(x)                       -- 或表调用 F.hardshrink{ x = x }
print(y:shape())                        -- {2, 2}
