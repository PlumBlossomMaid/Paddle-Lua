-- Example: paddle.nn.BCELoss
local paddle = require "paddle"
local nn = paddle.nn

local criterion = nn.BCELoss{}
local input = paddle.full{ {2, 3}, 0.5 }   -- 已过 sigmoid 的概率
local label = paddle.full{ {2, 3}, 1.0 }
local loss = criterion(input, label)
print(loss:ndim())                         -- 0
