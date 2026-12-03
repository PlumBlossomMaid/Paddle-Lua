-- Example: paddle.nn.functional.softmax
local paddle = require "paddle"
local F = paddle.nn.functional

local x = paddle.full{ {2, 3}, 1.0 }
local y = F.softmax(x)                       -- along the last dim by default (axis=-1)
print(y:shape())                        -- paddle.Size([2, 3])
