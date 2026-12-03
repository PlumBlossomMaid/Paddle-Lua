-- Example: paddle.nn.functional.pad
local paddle = require "paddle"
local F = paddle.nn.functional

local x = paddle.full{ { 1, 1, 3, 3 }, 1.0 }   -- [N,C,H,W]

-- reflect: edge mirroring (used by metrics like SSIM); constant is the default mode
local y = F.pad{ x, { 1, 1, 1, 1 }, "reflect" }
print("pad reflect:", y:shape()[3], y:shape()[4])

local z = F.pad{ x, { 1, 1, 1, 1 }, "constant", 0.0 }
print("pad constant:", z:shape()[3], z:shape()[4])
