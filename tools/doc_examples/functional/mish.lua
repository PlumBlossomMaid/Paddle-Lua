-- Example: paddle.nn.functional.mish
local paddle = require "paddle"
local F = paddle.nn.functional

local x = paddle.full{ {2, 2}, 1.0 }   -- positive input, avoids log/sqrt domain issues
local y = F.mish(x)                       -- or table call F.mish{ x = x }
print(y:shape())                        -- paddle.Size({2, 2})
