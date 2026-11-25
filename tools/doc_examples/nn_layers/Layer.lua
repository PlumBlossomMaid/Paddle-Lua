-- Example: paddle.nn.Layer(基类)
-- Layer 是所有层的基类,通常不直接实例化;自定义层继承它并实现 forward
local paddle = require "paddle"
local nn = paddle.nn

local Double = nn.Layer:extend()
function Double:_init() end
function Double:forward(x)
  return x * x                            -- 两侧须为 Tensor
end

local layer = Double{}
local x = paddle.full{ {2, 2}, 3.0 }
print(layer(x):item(1))                   -- 9.0
