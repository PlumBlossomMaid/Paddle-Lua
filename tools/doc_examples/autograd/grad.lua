-- Example: paddle.autograd.grad
local paddle = require "paddle"

local x = paddle.ones{ 2, 2 }
local w = paddle.full{ {2, 2}, 3.0 }
-- Lua 侧 pd_op_full 创建的 tensor 默认 stop_gradient=true(C 层 op 输出);
-- Python paddle.ones 默认 False(跟踪)。显式打开才进图。
x:set_stop_gradient(false)
w:set_stop_gradient(false)
local y = paddle.multiply(x, w)

-- 显式取梯度(不改图上已有梯度):dy/dx = w,dy/dw = x
local grads = paddle.autograd.grad{
  outputs = y,
  inputs = { x, w },
}
print(grads[1]:item(1))   -- 3.0(w 的值)
print(grads[2]:item(1))   -- 1.0(x 的值)
