-- Example: paddle.utils.cpp_extension.load
local paddle = require "paddle"

-- guard: examples do not compile by default; set PADDLE_DOCEX_BUILD=1 to really compile the custom op
if not os.getenv("PADDLE_DOCEX_BUILD") then
  print("skip: build example (set PADDLE_DOCEX_BUILD=1 to run)")
  return
end

local mod = paddle.utils.cpp_extension.load{
  name = "docex_custom_op",
  sources = { "examples/cpp/custom_relu.cc" },
}
print(type(mod))
