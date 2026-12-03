-- Example: paddle.topk
local paddle = require "paddle"

local x = paddle.full{ {1, 4}, 1.0 }
local topk = paddle.topk{ x = x, k = 2, axis = -1, sorted = true }
print(topk:shape())                                -- paddle.Size([1, 2])
