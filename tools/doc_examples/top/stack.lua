-- Example: paddle.stack
local paddle = require "paddle"

local a = paddle.full{ {2, 2}, 1.0 }
local b = paddle.full{ {2, 2}, 2.0 }
local s = paddle.stack{ { a, b } }                 -- adds a new dim, concatenating along axis=1
print(s:shape())                                   -- paddle.Size([2, 2, 2])
