-- Example: paddle.Tensor:register_hook -- backward gradient hook
local paddle = require "paddle"

local x = paddle.ones{ 4 }
x:set_stop_gradient(false)

-- hook(grad) sees the incoming gradient; it may return a replacement
-- tensor (or nil to keep it unchanged).
local seen
local h = x:register_hook(function(grad)
  seen = grad:item(1)
  return grad                       -- returning a tensor replaces the gradient
end)

local w = paddle.ones{ 4 }
w:set_stop_gradient(false)
local y = paddle.sum{ x * w }       -- dy/dx = w = 1
y:backward()
print(seen)                         -- 1.0 (the incoming gradient)
print(x:grad():item(1))             -- 1.0 (hook returned grad unchanged)

-- remove the hook; a later backward no longer runs it
h:remove()
