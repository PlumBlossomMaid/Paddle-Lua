-- Example: paddle.ones
local paddle = require "paddle"

local x = paddle.ones{ 2, 3 }
print(x:shape())     -- paddle.Size([2, 3])
print(x:item(1))     -- 1.0
