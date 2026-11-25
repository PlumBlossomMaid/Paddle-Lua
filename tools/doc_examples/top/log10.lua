-- Example: paddle.log10local paddle = require "paddle"

local x = paddle.full{ {2, 2}, 100.0 }
local y = paddle.log10{ x }
print(y:shape())                                   -- {2, 2}
