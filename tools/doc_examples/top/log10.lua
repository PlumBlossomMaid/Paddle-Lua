-- Example: paddle.log10
-- base-10 logarithm (element-wise, input must be a Tensor)
local paddle = require "paddle"

local x = paddle.full{ {2, 2}, 100.0 }
local y = paddle.log10{ x }
print(y:shape())                     -- paddle.Size({2, 2})
