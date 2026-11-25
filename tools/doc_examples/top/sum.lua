-- Example: paddle.sum
local paddle = require "paddle"

local x = paddle.full{ {2, 3}, 1.0 }
local s = paddle.sum{ x }              -- 全量归约 -> 0-d Tensor
print(s:ndim())                        -- 0
print(s:item())                        -- 6.0(每个元素都是 1)

-- 带轴向(1-based):按第 1 维求和 -> 形状 {3}
local r = paddle.sum{ x = x, axis = 1, keepdim = false }
print(r:shape())                       -- {3}
