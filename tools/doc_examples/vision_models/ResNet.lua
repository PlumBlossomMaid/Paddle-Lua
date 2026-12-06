-- Example: paddle.vision.models.ResNet
local paddle = require "paddle"
local vision = paddle.vision

-- a ResNet of custom depth built from BasicBlock (equivalent to resnet18's skeleton)
local net = vision.models.ResNet{
  Block = vision.models.BasicBlock,
  depth = 18,
  num_classes = 10,
}
local x = paddle.ones{ 1, 3, 64, 64 }
local y = net(x)
print(y:shape())                         -- paddle.Size({1, 10})
