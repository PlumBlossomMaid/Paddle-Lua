-- Example: paddle.vision.models.resnet50
local paddle = require "paddle"
local vision = paddle.vision

local net = vision.models.resnet50{ num_classes = 10 }   -- BottleneckBlock structure
local x = paddle.ones{ 1, 3, 64, 64 }
local y = net(x)
print(y:shape())                         -- paddle.Size([1, 10])
