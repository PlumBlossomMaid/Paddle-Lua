-- Example: paddle.nn.functional.binary_cross_entropy
local paddle = require "paddle"
local F = paddle.nn.functional

local input = paddle.full{ {2, 3}, 0.5 }   -- 已过 sigmoid 的概率
local label = paddle.full{ {2, 3}, 1.0 }
local loss = F.binary_cross_entropy{ input = input, label = label }
print(loss:ndim())                          -- 0
