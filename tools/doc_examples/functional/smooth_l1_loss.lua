-- Example: paddle.nn.functional.smooth_l1_loss
local paddle = require "paddle"
local F = paddle.nn.functional

local input = paddle.full{ {2, 3}, 1.0 }
local label = paddle.full{ {2, 3}, 0.0 }
local loss = F.smooth_l1_loss{ input = input, label = label }
print(loss:ndim())                      -- 0 (scalar, reduction=mean)
