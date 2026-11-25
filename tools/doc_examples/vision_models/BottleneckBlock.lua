-- Example: paddle.vision.models.BottleneckBlock
local paddle = require "paddle"
local vision = paddle.vision

-- 1x1 -> 3x3 -> 1x1 瓶颈结构(resnet50/101/152 用它)
local blk = vision.models.BottleneckBlock{ inplanes = 8, planes = 8 }
local x = paddle.ones{ 1, 8, 8, 8 }
local y = blk(x)
print(y:shape())                         -- {1, 32, 8, 8}(planes*4)
