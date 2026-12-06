-- Example: paddle.autograd.no_grad
local paddle = require "paddle"

-- inference / weight init: turn off gradient tracking to save memory
local out = paddle.autograd.no_grad(function()
  local x = paddle.ones{ 2, 2 }
  return x * x
end)
print(out:shape())                    -- paddle.Size({2, 2})
