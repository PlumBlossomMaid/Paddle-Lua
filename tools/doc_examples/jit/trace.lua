-- Example: paddle.jit.trace
local paddle = require "paddle"

-- 记录一次前向,得到可反复调用的静态前向(推理加速,P8)
local fn = function(x)
  return x * x
end
local traced = paddle.jit.trace{ fn = fn, example_inputs = paddle.ones{ 2, 2 } }
local y = traced(paddle.full{ {2, 2}, 3.0 })
print(y:shape())                          -- {2, 2}
