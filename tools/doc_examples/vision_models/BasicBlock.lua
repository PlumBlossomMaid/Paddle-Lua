-- Example: paddle.vision.models.BasicBlock
local paddle = require "paddle"
local vision = paddle.vision

-- ResNet's basic residual block (used by resnet18/34)
local blk = vision.models.BasicBlock{ inplanes = 8, planes = 8 }
local x = paddle.ones{ 1, 8, 8, 8 }
local y = blk(x)
print(y:shape())                         -- paddle.Size({1, 8, 8, 8})
