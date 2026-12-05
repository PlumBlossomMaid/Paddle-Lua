-- Example: paddle.matmul
local paddle = require "paddle"

local a = paddle.to_tensor{ { 1.5, 2.0 }, { 3.0, 4.0 } }
local b = paddle.to_tensor{ { 5.5, 6.0 }, { 7.0, 8.0 } }

print("matmul:       ", paddle.matmul(a, b):tolist()[1][1])   -- 1.5*5.5 + 2*7 = 22.25
print("matmul transY:", paddle.matmul{ a, b, transpose_y = true }:tolist()[1][1])  -- 1.5*5.5 + 2*6 = 20.25
