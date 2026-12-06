-- Example: paddle.argsort
local paddle = require "paddle"

local x = paddle.full{ {1, 3}, 2.0 }
local sorted = paddle.argsort{ x = x, axis = -1, descending = false }
print(sorted:shape())                              -- paddle.Size({1, 3})
