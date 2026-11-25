-- Example: paddle.vision.models.BasicBlock
local paddle = require "paddle"
local vision = paddle.vision

-- ResNet 的基本残差块(resnet18/34 用它)
local blk = vision.models.BasicBlock{ inplanes = 8, planes = 8 }
local x = paddle.ones{ 1, 8, 8, 8 }
local y = blk(x)
print(y:shape())                         -- {1, 8, 8, 8}
