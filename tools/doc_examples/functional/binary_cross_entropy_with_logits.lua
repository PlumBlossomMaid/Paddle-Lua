-- Example: paddle.nn.functional.binary_cross_entropy_with_logits
local paddle = require "paddle"
local F = paddle.nn.functional

local logits = paddle.full{ {2, 3}, 0.0 }   -- before sigmoid
local label = paddle.full{ {2, 3}, 1.0 }
local loss = F.binary_cross_entropy_with_logits{ logit = logits, label = label }
print(loss:ndim())                           -- 0
