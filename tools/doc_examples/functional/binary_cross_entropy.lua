-- Example: paddle.nn.functional.binary_cross_entropy
local paddle = require "paddle"
local F = paddle.nn.functional

local input = paddle.full{ {2, 3}, 0.5 }   -- probability after sigmoid
local label = paddle.full{ {2, 3}, 1.0 }
local loss = F.binary_cross_entropy{ input = input, label = label }
print(loss:ndim())                          -- 0
