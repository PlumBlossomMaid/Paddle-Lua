-- Example: paddle.cast
local paddle = require "paddle"

local x = paddle.full{ {2, 2}, 1.0 }             -- float32 by default
local y = paddle.cast{ x, "float64" }            -- change dtype
print(y:dtype())                                  -- float64
