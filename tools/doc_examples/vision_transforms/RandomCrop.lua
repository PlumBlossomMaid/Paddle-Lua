-- Example: paddle.vision.transforms.RandomCrop
local paddle = require "paddle"
local insight = require "insight"
local T = paddle.vision.transforms

local img = insight.Array{ 0, 64, 128, 192 }:to(insight.uint8):reshape{ 2, 2, 1 }
local out = T.RandomCrop{ size = 2 }(img)
print(out:shape())                        -- {2, 2, 1}
