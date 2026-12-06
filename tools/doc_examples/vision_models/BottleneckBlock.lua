-- Example: paddle.vision.models.BottleneckBlock
local paddle = require "paddle"
local vision = paddle.vision

-- 1x1 -> 3x3 -> 1x1 bottleneck (used by resnet50/101/152); inplanes must
-- equal planes*expansion (otherwise the shortcut path has no downsample and broadcast fails,
-- matching resnet.py:244-278 and _make_layer's downsample decision)
local blk = vision.models.BottleneckBlock{ inplanes = 32, planes = 8 }
local x = paddle.ones{ 1, 32, 8, 8 }
local y = blk(x)
print(y:shape())                         -- paddle.Size({1, 32, 8, 8})(planes*4)
