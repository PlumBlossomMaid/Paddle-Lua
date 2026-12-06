-- Example: paddle.nn.functional.leaky_relu
local paddle = require "paddle"
local F = paddle.nn.functional

local x = paddle.full{ {2, 2}, 1.0 }   -- positive input, avoids log/sqrt domain issues
local y = F.leaky_relu(x)                       -- or table call F.leaky_relu{ x = x }
print(y:shape())                        -- paddle.Size({2, 2})
