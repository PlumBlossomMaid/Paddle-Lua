-- Example: paddle.nn.functional.maxout
local paddle = require "paddle"
local F = paddle.nn.functional

local x = paddle.full{ {1, 4, 2, 2}, 1.0 }
local y = F.maxout{ x = x, groups = 2 }  -- groups 必选;axis 默认 2(1-based)
print(y:shape())                         -- {1, 2, 2, 2}
