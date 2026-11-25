-- Example: paddle.square
-- 逐元素 square(逐元素,输入需为 Tensor)
local paddle = require "paddle"

local x = paddle.full{ {2, 2}, 3.0 }
local y = paddle.square{ x }
print(y:shape())                     -- {2, 2}
