-- Example: paddle.autograd.backward
local paddle = require "paddle"

-- 前向建图(先打开梯度追踪:Lua 侧 pd_op_full 创建的 tensor 默认
-- stop_gradient=true,Python paddle.ones 默认 False,这里显式对齐)
local x = paddle.ones{ 2, 2 }
x:set_stop_gradient(false)
local w = paddle.full{ {2, 2}, 3.0 }
w:set_stop_gradient(false)
local y = paddle.multiply(x, w)

-- 从 y 反向传播(梯度落到图上所有需要梯度的输入)
paddle.autograd.backward{ tensors = y }

-- Tensor 侧等价入口:y:backward()
