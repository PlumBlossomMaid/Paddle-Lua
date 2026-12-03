-- Example: paddle.autograd.backward
local paddle = require "paddle"

-- forward builds the graph (turn on tracking first: tensors created by Lua-side pd_op_full
-- default to stop_gradient=true, while Python paddle.ones defaults to False -- aligned explicitly here)
local x = paddle.ones{ 2, 2 }
x:set_stop_gradient(false)
local w = paddle.full{ {2, 2}, 3.0 }
w:set_stop_gradient(false)
local y = paddle.multiply(x, w)

-- backpropagate from y (gradients land on every input of the graph that needs one)
paddle.autograd.backward{ tensors = y }

-- Tensor-side equivalent entry: y:backward()
