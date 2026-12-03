-- Example: paddle.log
-- natural logarithm ln (element-wise, input must be a Tensor)
local paddle = require "paddle"

local x = paddle.full{ {2, 2}, 2.718281828459045 }
local y = paddle.log{ x }
print(y:shape())                     -- paddle.Size([2, 2])
