-- Example: paddle.to_tensor
local paddle = require "paddle"

-- nested Lua table -> tensor: containing decimals defaults float32, all-integers defaults int64
local a = paddle.to_tensor{ { 1.5, -2.0 }, { 0.25, 4.0 } }
print("shape:", a:shape()[1], a:shape()[2])
print("first:", a:item(1))

local b = paddle.to_tensor{ { 1, 2, 3 }, dtype = "int32" }
print("int32 third:", b:item(3))
