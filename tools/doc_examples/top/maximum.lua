-- Example: paddle.maximumlocal paddle = require "paddle"

local a = paddle.full{ {2, 2}, 5.0 }
local b = paddle.full{ {2, 2}, 3.0 }
local y = paddle.maximum{ a, b }   -- 逐元素 max(a,b)print(y:item(1))                                   -- 5.0
