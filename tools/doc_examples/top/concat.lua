-- Example: paddle.concat
local paddle = require "paddle"

local a = paddle.full{ {2, 2}, 1.0 }
local b = paddle.full{ {2, 2}, 2.0 }
local c = paddle.concat{ { a, b } }               -- 沿 axis=1 拼接(不新增维度)
print(c:shape())                                   -- {2, 4}
