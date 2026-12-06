-- Example: paddle.sqrt
-- element-wise sqrt (element-wise, input must be a Tensor)
local paddle = require "paddle"

local x = paddle.full{ {2, 2}, 9.0 }
local y = paddle.sqrt{ x }
print(y:shape())                     -- paddle.Size({2, 2})
