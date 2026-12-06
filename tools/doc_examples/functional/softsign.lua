-- Example: paddle.nn.functional.softsign
local paddle = require "paddle"
local F = paddle.nn.functional

local x = paddle.full{ {2, 2}, 1.0 }   -- positive input, avoids log/sqrt domain issues
local y = F.softsign(x)                       -- or table call F.softsign{ x = x }
print(y:shape())                        -- paddle.Size({2, 2})
