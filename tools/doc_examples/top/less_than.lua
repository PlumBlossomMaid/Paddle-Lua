-- Example: paddle.less_thanlocal paddle = require "paddle"

local a = paddle.full{ {2, 2}, 3.0 }
local b = paddle.full{ {2, 2}, 3.0 }
local r = paddle.less_than{ a, b }   -- a < bprint(r:shape())                                   -- {2, 2}(逐元素比较)
