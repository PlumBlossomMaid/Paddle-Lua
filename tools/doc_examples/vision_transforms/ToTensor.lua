-- Example: paddle.vision.transforms.ToTensor
local paddle = require "paddle"
local insight = require "insight"
local T = paddle.vision.transforms

-- HWC uint8 -> CHW float32(/255)
local img = insight.Array{ 0, 64, 128, 255 }:to(insight.uint8):reshape{ 2, 2, 1 }
local t = T.ToTensor{}(img)
print(t:shape())                         -- paddle.Size({1, 2, 2})(CHW)
