-- Example: paddle.autograd.grad
local paddle = require "paddle"

local x = paddle.ones{ 2, 2 }
local w = paddle.full{ {2, 2}, 3.0 }
-- tensors created by Lua-side pd_op_full default to stop_gradient=true (C-layer op output);
-- Python paddle.ones defaults to False (tracked). Tracking must be turned on explicitly to join the graph.
x:set_stop_gradient(false)
w:set_stop_gradient(false)
local y = paddle.multiply(x, w)

-- take gradients explicitly (does not change gradients already on the graph): dy/dx = w, dy/dw = x
local grads = paddle.autograd.grad{
  outputs = y,
  inputs = { x, w },
}
print(grads[1]:item(1))   -- 3.0 (the value of w)
print(grads[2]:item(1))   -- 1.0 (the value of x)
