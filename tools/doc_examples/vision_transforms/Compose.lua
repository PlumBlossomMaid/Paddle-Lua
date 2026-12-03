-- Example: paddle.vision.transforms.Compose
local paddle = require "paddle"
local insight = require "insight"
local T = paddle.vision.transforms

-- combine several transforms; applied to the input in order
local t = T.Compose{ transforms = {
  T.ToTensor{},
  T.Normalize{ mean = { 0.5, 0.5, 0.5 }, std = { 0.5, 0.5, 0.5 } },
} }
local img = insight.Array{ 64, 128, 192, 255 }:to(insight.uint8):reshape{ 2, 2, 1 }
print(table.concat(img.shape, ", "))    -- input HWC uint8 (shape is an attribute)
