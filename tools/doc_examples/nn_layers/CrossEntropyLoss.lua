-- Example: paddle.nn.CrossEntropyLoss
local paddle = require "paddle"
local nn = paddle.nn

local criterion = nn.CrossEntropyLoss{ reduction = "mean" }   -- all ctor params optional
local logits = paddle.full{ {2, 3}, 0.5 }                     -- [N, C]
local label = paddle.full{ {2}, 1, "int64" }                 -- 1-based class id
local loss = criterion(logits, label)
print(loss:ndim())                                           -- 0 (scalar)
