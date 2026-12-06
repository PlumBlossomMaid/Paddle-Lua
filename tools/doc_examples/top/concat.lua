-- Example: paddle.concat
local paddle = require "paddle"

local a = paddle.full{ {2, 2}, 1.0 }
local b = paddle.full{ {2, 2}, 2.0 }
local c = paddle.concat{ { a, b } }               -- concatenate along axis=1 (default, the first dim)
print(c:shape())                                   -- paddle.Size({4, 2})
