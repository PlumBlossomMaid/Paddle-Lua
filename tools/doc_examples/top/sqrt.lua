-- Example: paddle.sqrtlocal paddle = require "paddle"

local x = paddle.full{ {2, 2}, 9.0 }
local y = paddle.sqrt{ x }
print(y:shape())                                   -- {2, 2}
