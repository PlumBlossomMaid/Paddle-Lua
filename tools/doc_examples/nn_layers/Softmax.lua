-- Example: paddle.nn.Softmax
local paddle = require "paddle"
local nn = paddle.nn

local layer = nn.Softmax{ axis = -1 }   -- along the last dim
local x = paddle.full{ {2, 3}, 1.0 }
print(layer(x):shape())                  -- paddle.Size([2, 3])
