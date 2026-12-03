-- Example: paddle.nn.Layer (base class)
-- Layer is the base class of all layers, usually not instantiated directly; custom layers
-- subclass it and implement forward. Inheritance uses Penlight: local class = require "pl.class"; class(Base)
-- (plan/foundations.md sec.1, C11/D25: the class system is pl.class; there is no :extend())
local class = require "pl.class"
local paddle = require "paddle"
local nn = paddle.nn

local Double = class(nn.Layer)             -- Penlight inheritance
function Double:_init()
  self:super()                             -- base-class construction (seeds training etc.)
end
function Double:forward(x)
  return paddle.multiply(x, x)
end

local layer = Double{}
local x = paddle.full{ {2, 2}, 3.0 }
print(layer(x):item(1))                   -- 9.0
