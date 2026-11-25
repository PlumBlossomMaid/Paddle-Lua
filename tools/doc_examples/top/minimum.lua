-- Example: paddle.minimum
-- 逐元素取小(逐元素,两侧均为 Tensor;标量操作数随 broadcast 批次)
local paddle = require "paddle"

local a = paddle.full{ {2, 2}, 5.0 }
local x = paddle.full{ {2, 2}, 3.0 }
local y = paddle.minimum{ a, x }
print(y:shape())                     -- {2, 2}
