-- Example: paddle.vision.transforms.RandomHorizontalFlip
local paddle = require "paddle"
local insight = require "insight"
local T = paddle.vision.transforms

local img = insight.Array{ 0, 64, 128, 192 }:to(insight.uint8):reshape{ 2, 2, 1 }
local out = T.RandomHorizontalFlip{ prob = 0.0 }(img)   -- prob=0: no flip (deterministic)
print(table.concat(out.shape, ", "))                    -- 2, 2, 1
