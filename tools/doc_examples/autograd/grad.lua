-- Example: paddle.autograd.grad
local paddle = require "paddle"

local x = paddle.ones{ 2, 2 }
local w = paddle.full{ {2, 2}, 3.0 }
local y = paddle.multiply(x, w)

-- 显式取梯度(不改图上已有梯度):dy/dx = w,dy/dw = x
local grads = paddle.autograd.grad{
  outputs = y,
  inputs = { x, w },
}
print(grads[1]:item(1))   -- 3.0(w 的值)
print(grads[2]:item(1))   -- 1.0(x 的值)
