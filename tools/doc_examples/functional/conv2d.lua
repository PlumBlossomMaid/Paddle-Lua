-- Example: paddle.nn.functional.conv2d
local paddle = require "paddle"
local F = paddle.nn.functional

local x = paddle.full{ { 1, 1, 3, 3 }, 1.0 }   -- [N,C,H,W] 全 1
local w = paddle.full{ { 1, 1, 2, 2 }, 1.0 }   -- 2x2 卷积核

-- padding=1 → 输出 4x4(stride/dilation 默认 1,groups 默认 1)
local y = F.conv2d{ x, w, padding = 1 }

-- bias 可选:F.conv2d{ x, w, bias = bias, padding = 1 }
print("conv2d:", y:shape()[1], y:shape()[2], y:shape()[3], y:shape()[4])
