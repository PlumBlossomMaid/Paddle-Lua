-- Example: paddle.utils.cpp_extension.load
local paddle = require "paddle"

-- 守卫:示例默认不编译;设 PADDLE_DOCEX_BUILD=1 才真实编译自定义算子
if not os.getenv("PADDLE_DOCEX_BUILD") then
  print("skip: build example (set PADDLE_DOCEX_BUILD=1 to run)")
  return
end

local mod = paddle.utils.cpp_extension.load{
  name = "docex_custom_op",
  sources = { "examples/cpp/custom_relu.cc" },
}
print(type(mod))
