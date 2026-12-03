-- Example: paddle.nn.ThresholdedReLU
local paddle = require "paddle"
local nn = paddle.nn

local layer = nn.ThresholdedReLU{}           -- no-arg construction (default params)
local x = paddle.full{ {2, 2}, 1.0 }   -- positive input, avoids log/sqrt domain issues
local y = layer(x)
print(y:shape())                        -- paddle.Size([2, 2])
