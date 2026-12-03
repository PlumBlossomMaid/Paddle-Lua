-- Example: paddle.sum
local paddle = require "paddle"

local x = paddle.full{ {2, 3}, 1.0 }
local s = paddle.sum{ x }              -- full reduction -> 0-d Tensor
print(s:ndim())                        -- 0
print(s:item())                        -- 6.0 (every element is 1)

-- with an axis (1-based): sum over dim 1 -> shape {3}
local r = paddle.sum{ x = x, axis = 1, keepdim = false }
print(r:shape())                       -- paddle.Size([3])
