-- Example: paddle.nn.Layer(基类)
-- Layer 是所有层的基类,通常不直接实例化;自定义层继承它并实现 forward。
-- 继承用 Penlight 的写法:local class = require "pl.class"; class(基类)
-- (plan/foundations.md §1,C11/D25:类系统 = pl.class,没有 :extend())
local class = require "pl.class"
local paddle = require "paddle"
local nn = paddle.nn

local Double = class(nn.Layer)             -- Penlight 继承
function Double:_init()
  self:super()                             -- 基类构造(播种 training 等)
end
function Double:forward(x)
  return paddle.multiply(x, x)
end

local layer = Double{}
local x = paddle.full{ {2, 2}, 3.0 }
print(layer(x):item(1))                   -- 9.0
