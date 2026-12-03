-- Example: paddle.argmax
local paddle = require "paddle"

local x = paddle.full{ {2, 3}, 1.0 }
-- index of the max value along axis (1-based) (note: the returned index is also 1-based)
local idx = paddle.argmax{ x = x, axis = 2 }
print(idx:shape())                                 -- paddle.Size([2, 1])
