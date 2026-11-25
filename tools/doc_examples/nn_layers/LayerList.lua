-- Example: paddle.nn.LayerList
local paddle = require "paddle"
local nn = paddle.nn

local ml = nn.LayerList{}
ml:append(nn.ReLU{})
ml:append(nn.Sigmoid{})
print(ml:len())                          -- 2(继承 Layer;用 ml:len()/ml:iter(),勿 ipairs)
