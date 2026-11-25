-- Example: paddle.concat
local paddle = require "paddle"

local a = paddle.full{ {2, 2}, 1.0 }
local b = paddle.full{ {2, 2}, 2.0 }
local c = paddle.concat{ { a, b } }               -- 沿 axis=1(默认,第一维)拼接
print(c:shape())                                   -- {4, 2}
