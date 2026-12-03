-- Example: paddle.unsqueeze
local paddle = require "paddle"

local x = paddle.full{ {2, 3}, 1.0 }
local y = paddle.unsqueeze{ x = x, axis = 1 }     -- 1-based axis
print(y:shape())                                   -- paddle.Size([1, 2, 3])
