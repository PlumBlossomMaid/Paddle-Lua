-- Example: paddle.nn.ReLU
local paddle = require "paddle"
local nn = paddle.nn

local x = paddle.full{ {2, 3}, -1.0 }   -- 全 -1(ReLU 把负数变 0)
local y = nn.ReLU{}(x)                   -- 无参构造,实例直接调用
print(y:shape())                         -- {2, 3}
print(y:item(1))                         -- 0.0

-- 等价函数式:paddle.nn.functional.relu{ x }
