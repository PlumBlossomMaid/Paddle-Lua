-- Example: paddle.vision.models.resnet18
local paddle = require "paddle"
local vision = paddle.vision

local net = vision.models.resnet18{ num_classes = 10 }
local x = paddle.ones{ 1, 3, 64, 64 }   -- 小图(全局平均池化自适应)
local y = net(x)
print(y:shape())                         -- {1, 10}
