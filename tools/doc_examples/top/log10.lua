-- Example: paddle.log10
-- 以 10 为底(逐元素,输入需为 Tensor)
local paddle = require "paddle"

local x = paddle.full{ {2, 2}, 100.0 }
local y = paddle.log10{ x }
print(y:shape())                     -- {2, 2}
