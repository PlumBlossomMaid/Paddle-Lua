-- Example: paddle.nn.functional.max_pool2d
local paddle = require "paddle"
local F = paddle.nn.functional

local x = paddle.full{ {1, 1, 4, 4}, 1.0 }
local y = F.max_pool2d{ x = x, kernel_size = 2 }
print(y:shape())                        -- paddle.Size([1, 1, 2, 2])
