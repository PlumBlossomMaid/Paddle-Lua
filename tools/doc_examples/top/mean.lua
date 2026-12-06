-- Example: paddle.mean
local paddle = require "paddle"

local x = paddle.full{ {2, 3}, 1.0 }
local m = paddle.mean{ x }                        -- full mean -> 0-d
print(m:item())                                    -- 1.0

local axis_mean = paddle.mean{ x = x, axis = 1, keepdim = false }
print(axis_mean:shape())                           -- paddle.Size({3})
