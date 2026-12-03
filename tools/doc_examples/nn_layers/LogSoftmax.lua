-- Example: paddle.nn.LogSoftmax
local paddle = require "paddle"
local nn = paddle.nn

local layer = nn.LogSoftmax{ axis = -1 }
local x = paddle.full{ {2, 3}, 1.0 }
print(layer(x):shape())                  -- paddle.Size([2, 3])
