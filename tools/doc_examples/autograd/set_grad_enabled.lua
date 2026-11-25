-- Example: paddle.autograd.set_grad_enabled
local paddle = require "paddle"

print(paddle.autograd.is_grad_enabled())   -- true(默认)
paddle.autograd.set_grad_enabled(false)
print(paddle.autograd.is_grad_enabled())   -- false
paddle.autograd.set_grad_enabled(true)     -- 记得恢复
