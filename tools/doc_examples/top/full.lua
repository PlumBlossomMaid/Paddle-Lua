-- Example: paddle.full
local paddle = require "paddle"

local x = paddle.full{ {2, 2}, 7.0 }   -- 表内位置:shape, fill_value
print(x:shape())                        -- {2, 2}
print(x:item(1))                        -- 7.0
