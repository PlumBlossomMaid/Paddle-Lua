-- Example: paddle.nn.functional.gumbel_softmax
local paddle = require "paddle"
local F = paddle.nn.functional

local x = paddle.full{ {2, 3}, 0.5 }
local y = F.gumbel_softmax{ x = x }    -- hard=false by default
print(y:shape())                        -- paddle.Size([2, 3])
