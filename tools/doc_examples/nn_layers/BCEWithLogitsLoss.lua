-- Example: paddle.nn.BCEWithLogitsLoss
local paddle = require "paddle"
local nn = paddle.nn

local criterion = nn.BCEWithLogitsLoss{}
local input = paddle.full{ {2, 3}, 0.0 }   -- before sigmoid
local label = paddle.full{ {2, 3}, 1.0 }
local loss = criterion(input, label)
print(loss:ndim())                         -- 0
