-- Example: paddle.nn.PReLU
local paddle = require "paddle"
local nn = paddle.nn

local layer = nn.PReLU{ num_parameters = 1, init = 0.25 }
local x = paddle.full{ {2, 2}, 1.0 }
print(layer(x):shape())                  -- paddle.Size({2, 2})
