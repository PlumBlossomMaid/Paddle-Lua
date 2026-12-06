-- Example: paddle.abs
local paddle = require "paddle"

local x = paddle.full{ {2, 2}, -1.0 }
local y = paddle.abs{ x }
print(y:shape())        -- paddle.Size({2, 2})
print(y:item(1))        -- 1.0
