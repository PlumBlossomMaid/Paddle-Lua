-- Example: paddle.nn.L1Loss
local paddle = require "paddle"
local nn = paddle.nn

local criterion = nn.L1Loss{ reduction = "mean" }
local input = paddle.full{ {2, 3}, 1.0 }
local label = paddle.full{ {2, 3}, 0.0 }
local loss = criterion(input, label)
print(loss:ndim())                       -- 0
