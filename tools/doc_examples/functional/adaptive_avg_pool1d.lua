-- Example: paddle.nn.functional.adaptive_avg_pool1d
local paddle = require "paddle"
local F = paddle.nn.functional

local x = paddle.full{ {1, 1, 4}, 1.0 }
local y = F.adaptive_avg_pool1d{ x = x, output_size = 2 }
print(y:shape())                        -- paddle.Size({1, 1, 2})
