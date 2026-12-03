-- Example: paddle.nn.functional.conv2d
local paddle = require "paddle"
local F = paddle.nn.functional

local x = paddle.full{ { 1, 1, 3, 3 }, 1.0 }   -- [N,C,H,W] all ones
local w = paddle.full{ { 1, 1, 2, 2 }, 1.0 }   -- 2x2 conv kernel

-- padding=1 -> output 4x4 (stride/dilation default 1, groups default 1)
local y = F.conv2d{ x, w, padding = 1 }

-- bias optional: F.conv2d{ x, w, bias = bias, padding = 1 }
print("conv2d:", y:shape()[1], y:shape()[2], y:shape()[3], y:shape()[4])
