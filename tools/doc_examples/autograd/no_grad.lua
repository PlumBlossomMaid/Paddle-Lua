-- Example: paddle.autograd.no_grad
local paddle = require "paddle"

-- 推理 / 初始化权重:关梯度追踪,省显存
local out = paddle.autograd.no_grad(function()
  local x = paddle.ones{ 2, 2 }
  return x * x
end)
print(out:shape())                    -- {2, 2}
