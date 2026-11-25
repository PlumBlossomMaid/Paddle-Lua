-- Example: paddle.multiply
local paddle = require "paddle"

local a = paddle.full{ {2, 2}, 2.0 }
local b = paddle.full{ {2, 2}, 3.0 }
local y = paddle.multiply{ a, b }   -- element-wise a * b
print(y:item(1))                    -- 6.0

-- 逐元素减法 / 除法 / 最大 / 最小同形:paddle.subtract / divide / maximum / minimum
