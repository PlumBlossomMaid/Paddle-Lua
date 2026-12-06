-- Example: paddle.nn.Maxout
local paddle = require "paddle"
local nn = paddle.nn

local layer = nn.Maxout{ groups = 2 }    -- groups required; axis defaults to 2 (1-based)
local x = paddle.full{ {1, 4, 2, 2}, 1.0 }
print(layer(x):shape())                  -- paddle.Size({1, 2, 2, 2})
