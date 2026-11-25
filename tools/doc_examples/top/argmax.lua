-- Example: paddle.argmax
local paddle = require "paddle"

local x = paddle.full{ {2, 3}, 1.0 }
-- 沿 axis(1-based)取最大值所在下标(注意:返回下标也是 1-based)
local idx = paddle.argmax{ x = x, axis = 2 }
print(idx:shape())                                 -- {2, 1}
