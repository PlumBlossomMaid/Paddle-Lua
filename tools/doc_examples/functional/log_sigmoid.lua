-- Example: paddle.nn.functional.log_sigmoid
local paddle = require "paddle"
local F = paddle.nn.functional

local x = paddle.full{ {2, 2}, 1.0 }   -- positive input, avoids log/sqrt domain issues
local y = F.log_sigmoid(x)                       -- or table call F.log_sigmoid{ x = x }
print(y:shape())                        -- paddle.Size([2, 2])
