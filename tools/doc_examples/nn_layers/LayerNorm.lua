-- Example: paddle.nn.LayerNorm
local paddle = require "paddle"
local nn = paddle.nn

local layer = nn.LayerNorm{ normalized_shape = 4 }
local x = paddle.full{ {2, 4}, 1.0 }
print(layer(x):shape())                     -- paddle.Size({2, 4})
