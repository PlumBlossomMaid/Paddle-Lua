-- Example: paddle.nn.Dropout
local paddle = require "paddle"
local nn = paddle.nn

local layer = nn.Dropout{ p = 0.0 }   -- p=0:不置零(示例确定性)
local x = paddle.ones{ 2, 3 }
print(layer(x):shape())                -- {2, 3}
