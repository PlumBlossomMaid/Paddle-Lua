-- Example: paddle.vision.models.resnet34
local paddle = require "paddle"
local vision = paddle.vision

local net = vision.models.resnet34{ num_classes = 10 }
local x = paddle.ones{ 1, 3, 64, 64 }
local y = net(x)
print(y:shape())                         -- paddle.Size([1, 10])
