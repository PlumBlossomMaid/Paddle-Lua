-- Example: paddle.nn.functional.prelu
local paddle = require "paddle"
local F = paddle.nn.functional

local x = paddle.full{ {2, 2}, 1.0 }
local w = paddle.full{ {1}, 0.25 }     -- numel==1: all channels share slope
local y = F.prelu{ x = x, weight = w }
print(y:shape())                        -- paddle.Size({2, 2})
