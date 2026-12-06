-- Example: paddle.jit.trace
local paddle = require "paddle"

-- record one forward pass to get a reusable static forward (inference acceleration, P8)
local fn = function(x)
  return x * x
end
local traced = paddle.jit.trace{ fn = fn, example_inputs = paddle.ones{ 2, 2 } }
local y = traced(paddle.full{ {2, 2}, 3.0 })
print(y:shape())                          -- paddle.Size({2, 2})
