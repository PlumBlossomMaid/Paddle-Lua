-- Example: paddle.stack
local paddle = require "paddle"

local a = paddle.full{ {2, 2}, 1.0 }
local b = paddle.full{ {2, 2}, 2.0 }
local s = paddle.stack{ { a, b } }                 -- 新增一维,沿 axis=1 拼接
print(s:shape())                                   -- {2, 2, 2}
