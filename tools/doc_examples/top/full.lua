-- Example: paddle.full
local paddle = require "paddle"

local x = paddle.full{ {2, 2}, 7.0 }   -- in-table positional: shape, fill_value
print(x:shape())                        -- paddle.Size({2, 2})
print(x:item(1))                        -- 7.0
