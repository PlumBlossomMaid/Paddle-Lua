-- Example: paddle.nn.functional.swish
local paddle = require "paddle"
local F = paddle.nn.functional

local x = paddle.full{ {2, 2}, 1.0 }   -- positive input, avoids log/sqrt domain issues
local y = F.swish(x)                       -- or table call F.swish{ x = x }
print(y:shape())                        -- paddle.Size({2, 2})
