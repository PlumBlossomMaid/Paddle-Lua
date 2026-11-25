-- Example: paddle.cast
local paddle = require "paddle"

local x = paddle.full{ {2, 2}, 1.0 }             -- 默认 float32
local y = paddle.cast{ x, "float64" }            -- 换 dtype
print(y:dtype())                                  -- float64
