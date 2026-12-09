-- Example: paddle.to_tensor
local paddle = require "paddle"

-- nested Lua table -> tensor: lands on the default dtype (float32) whether or
-- not the values are whole; ask for int64 explicitly when you need integers.
local a = paddle.to_tensor{ { 1.5, -2.0 }, { 0.25, 4.0 } }
print("shape:", a:shape()[1], a:shape()[2])
print("first:", a:item(1))

local b = paddle.to_tensor{ { 1, 2, 3 }, dtype = "int32" }
print("int32 third:", b:item(3))
print("int32 dtype:", tostring(b.dtype))

local c = paddle.to_tensor{ { 1, 2, 3 }, dtype = "int64" }
print("int64 dtype:", tostring(c.dtype))
