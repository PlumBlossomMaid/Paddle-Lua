-- Example: paddle.nn.functional.dropout
local paddle = require "paddle"
local F = paddle.nn.functional

local x = paddle.full{ {2, 3}, 1.0 }
local y = F.dropout{ x = x, p = 0.0 }   -- p=0: no zeroing (deterministic example)
print(y:shape())                        -- paddle.Size({2, 3})
