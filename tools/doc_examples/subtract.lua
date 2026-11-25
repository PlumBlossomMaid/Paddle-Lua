-- Example: paddle.subtractlocal paddle = require "paddle"

local a = paddle.full{ {2, 2}, 5.0 }
local b = paddle.full{ {2, 2}, 3.0 }
local y = paddle.subtract{ a, b }   -- a - bprint(y:item(1))                                   -- 2.0
