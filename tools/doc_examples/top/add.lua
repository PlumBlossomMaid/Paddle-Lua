-- Example: paddle.add
local paddle = require "paddle"

local x = paddle.full{ { 2 }, 1.0 }
local y = paddle.full{ { 2 }, 2.0 }

print("add:      ", paddle.add{ x, y }:item(1))
print("add alpha:", paddle.add{ x, y, alpha = 2 }:item(1))   -- 1 + 2*2
