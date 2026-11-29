-- Example: paddle.nn.initializer.XavierUniform
local paddle = require "paddle"
local nn = paddle.nn
local init = nn.initializer

local layer = nn.Linear{ in_features = 8, out_features = 8,
                         weight_attr = init.XavierUniform{} }
-- limit = gain * sqrt(6 / (fan_in + fan_out)) = sqrt(6/16)
local bound = math.sqrt(6.0 / 16.0)
local inside = true
for i = 1, 64 do
  if math.abs(layer.weight:item(i)) > bound then inside = false end
end
print("weight inside Xavier bound:", inside)
