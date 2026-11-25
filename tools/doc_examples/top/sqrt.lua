-- Example: paddle.sqrt
-- 逐元素 sqrt(逐元素,输入需为 Tensor)
local paddle = require "paddle"

local x = paddle.full{ {2, 2}, 9.0 }
local y = paddle.sqrt{ x }
print(y:shape())                     -- {2, 2}
