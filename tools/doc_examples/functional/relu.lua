-- Example: paddle.nn.functional.relu
local paddle = require "paddle"
local F = paddle.nn.functional

local x = paddle.full{ {2, 2}, 1.0 }   -- positive input, avoids log/sqrt domain issues
local y = F.relu(x)                       -- or table call F.relu{ x = x }
print(y:shape())                        -- paddle.Size([2, 2])
