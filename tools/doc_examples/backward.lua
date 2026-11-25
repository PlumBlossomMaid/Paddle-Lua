-- Example: paddle.autograd.backward
local paddle = require "paddle"

-- 前向建图(默认开启梯度追踪)
local x = paddle.ones{ 2, 2 }
local w = paddle.full{ {2, 2}, 3.0 }
local y = paddle.multiply(x, w)

-- 从 y 反向传播(梯度落到图上所有需要梯度的输入)
paddle.autograd.backward{ tensors = y }

-- Tensor 侧等价入口:y:backward()
