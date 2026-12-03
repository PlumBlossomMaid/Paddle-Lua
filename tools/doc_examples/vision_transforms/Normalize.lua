-- Example: paddle.vision.transforms.Normalize
local paddle = require "paddle"
local insight = require "insight"
local T = paddle.vision.transforms

local img = insight.Array{ 64, 128, 192, 255 }:to(insight.uint8):reshape{ 2, 2, 1 }
local t = T.Normalize{ mean = { 128 }, std = { 64 }, data_format = "HWC" }(img)
print(table.concat(t.shape, ", "))       -- 2, 2, 1 (Insight-level op, shape is an attribute)
