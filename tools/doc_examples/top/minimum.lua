-- Example: paddle.minimumlocal paddle = require "paddle"

local a = paddle.full{ {2, 2}, 5.0 }
local b = paddle.full{ {2, 2}, 3.0 }
local y = paddle.minimum{ a, b }   -- 逐元素 min(a,b)print(y:item(1))                                   -- 3.0
