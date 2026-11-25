-- Example: paddle.nn.Sigmoid
local paddle = require "paddle"
local nn = paddle.nn

local layer = nn.Sigmoid{}           -- 无参构造(默认参数)
local x = paddle.full{ {2, 2}, 1.0 }   -- 正数输入,避开 log/sqrt 类域问题
local y = layer(x)
print(y:shape())                        -- {2, 2}
