-- Example: paddle.loglocal paddle = require "paddle"

local x = paddle.full{ {2, 2}, 2.718281828459045 }
local y = paddle.log{ x }
print(y:shape())                                   -- {2, 2}
-- 自然对数 ln
