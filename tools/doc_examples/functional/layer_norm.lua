-- Example: paddle.nn.functional.layer_norm
local paddle = require "paddle"
local F = paddle.nn.functional

local x = paddle.full{ {2, 4}, 1.0 }
local y = F.layer_norm{ x = x, normalized_shape = 4 }
print(y:shape())                        -- paddle.Size([2, 4])
