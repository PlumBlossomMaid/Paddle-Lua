-- Example: paddle.nn.functional.pad
local paddle = require "paddle"
local F = paddle.nn.functional

local x = paddle.full{ { 1, 1, 3, 3 }, 1.0 }   -- [N,C,H,W]

-- reflect:边界镜像(SSIM 等指标用它);constant 是默认模式
local y = F.pad{ x, { 1, 1, 1, 1 }, "reflect" }
print("pad reflect:", y:shape()[3], y:shape()[4])

local z = F.pad{ x, { 1, 1, 1, 1 }, "constant", 0.0 }
print("pad constant:", z:shape()[3], z:shape()[4])
