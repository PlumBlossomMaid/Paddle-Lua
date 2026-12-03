-- Example: paddle.autograd.set_grad_enabled
local paddle = require "paddle"

print(paddle.autograd.is_grad_enabled())   -- true (default)
paddle.autograd.set_grad_enabled(false)
print(paddle.autograd.is_grad_enabled())   -- false
paddle.autograd.set_grad_enabled(true)     -- remember to restore
