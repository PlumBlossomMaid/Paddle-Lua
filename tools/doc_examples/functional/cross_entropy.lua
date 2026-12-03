-- Example: paddle.nn.functional.cross_entropy
local paddle = require "paddle"
local F = paddle.nn.functional

local logits = paddle.full{ {2, 3}, 0.5 }        -- [N, C]
local label = paddle.full{ {2}, 1, "int64" }     -- 1-based class id(C4)
local loss = F.cross_entropy{ input = logits, label = label }
print(loss:ndim())                               -- 0 (scalar)
