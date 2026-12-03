-- Example: paddle.nn.functional.celu
local paddle = require "paddle"
local F = paddle.nn.functional

local x = paddle.full{ {2, 2}, 1.0 }   -- positive input, avoids log/sqrt domain issues
local y = F.celu(x)                       -- or table call F.celu{ x = x }
print(y:shape())                        -- paddle.Size([2, 2])
