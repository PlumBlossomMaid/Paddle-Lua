-- Example: paddle.vision.models.BottleneckBlock
local paddle = require "paddle"
local vision = paddle.vision

-- 1x1 -> 3x3 -> 1x1 瓶颈结构(resnet50/101/152 用它);inplanes 必须
-- 等于 planes*expansion(否则 shortcut 路径无 downsample,broadcast 失败,
-- resnet.py:244-278 与 _make_layer 的 downsample 判定配套)
local blk = vision.models.BottleneckBlock{ inplanes = 32, planes = 8 }
local x = paddle.ones{ 1, 32, 8, 8 }
local y = blk(x)
print(y:shape())                         -- {1, 32, 8, 8}(planes*4)
