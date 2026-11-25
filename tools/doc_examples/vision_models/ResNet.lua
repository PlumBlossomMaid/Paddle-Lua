-- Example: paddle.vision.models.ResNet
local paddle = require "paddle"
local vision = paddle.vision

-- 用 BasicBlock 自定义深度的 ResNet(等价 resnet18 的骨架)
local net = vision.models.ResNet{
  Block = vision.models.BasicBlock,
  depth = 18,
  num_classes = 10,
}
local x = paddle.ones{ 1, 3, 64, 64 }
local y = net(x)
print(y:shape())                         -- {1, 10}
