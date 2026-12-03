-- Example: paddle.nn.ReLU
local paddle = require "paddle"
local nn = paddle.nn

local x = paddle.full{ {2, 3}, -1.0 }   -- all -1 (ReLU turns negatives into 0)
local y = nn.ReLU{}(x)                   -- no-arg construction, instance called directly
print(y:shape())                         -- paddle.Size([2, 3])
print(y:item(1))                         -- 0.0

-- equivalent functional form: paddle.nn.functional.relu{ x }
