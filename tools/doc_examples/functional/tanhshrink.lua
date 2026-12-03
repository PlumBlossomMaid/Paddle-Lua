-- Example: paddle.nn.functional.tanhshrink
local paddle = require "paddle"
local F = paddle.nn.functional

local x = paddle.full{ {2, 2}, 1.0 }   -- positive input, avoids log/sqrt domain issues
local y = F.tanhshrink(x)                       -- or table call F.tanhshrink{ x = x }
print(y:shape())                        -- paddle.Size([2, 2])
