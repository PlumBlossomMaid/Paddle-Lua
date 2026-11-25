-- Example: paddle.vision.transforms.Resize
local paddle = require "paddle"
local insight = require "insight"
local T = paddle.vision.transforms

local img = insight.Array{ 0, 64, 128, 255 }:to(insight.uint8):reshape{ 2, 2, 1 }
local out = T.Resize{ size = { 4, 4 }, interpolation = "nearest" }(img)
print(out:shape())                       -- {4, 4, 1}
