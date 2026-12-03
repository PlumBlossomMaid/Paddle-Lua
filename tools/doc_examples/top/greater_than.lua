-- Example: paddle.greater_than
-- element-wise greater-than (element-wise, both operands are Tensors; a scalar operand joins via broadcast)
local paddle = require "paddle"

local a = paddle.full{ {2, 2}, 5.0 }
local x = paddle.full{ {2, 2}, 3.0 }
local y = paddle.greater_than{ a, x }
print(y:shape())                     -- paddle.Size([2, 2])
