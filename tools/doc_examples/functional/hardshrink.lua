-- Example: paddle.nn.functional.hardshrink
local paddle = require "paddle"
local F = paddle.nn.functional

local x = paddle.full{ {2, 2}, 1.0 }   -- positive input, avoids log/sqrt domain issues
local y = F.hardshrink(x)                       -- or table call F.hardshrink{ x = x }
print(y:shape())                        -- paddle.Size([2, 2])
