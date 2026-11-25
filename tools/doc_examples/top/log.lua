-- Example: paddle.log
-- 自然对数 ln(逐元素,输入需为 Tensor)
local paddle = require "paddle"

local x = paddle.full{ {2, 2}, 2.718281828459045 }
local y = paddle.log{ x }
print(y:shape())                     -- {2, 2}
