-- Example: paddle.square
-- element-wise square (element-wise, input must be a Tensor)
local paddle = require "paddle"

local x = paddle.full{ {2, 2}, 3.0 }
local y = paddle.square{ x }
print(y:shape())                     -- paddle.Size([2, 2])
