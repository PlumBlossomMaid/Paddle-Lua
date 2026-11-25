-- Example: paddle.greater_thanlocal paddle = require "paddle"

local a = paddle.full{ {2, 2}, 3.0 }
local b = paddle.full{ {2, 2}, 3.0 }
local r = paddle.greater_than{ a, b }   -- a > bprint(r:shape())                                   -- {2, 2}(逐元素比较)
