-- Example: paddle.nn.initializer.KaimingUniform
local paddle = require "paddle"
local nn = paddle.nn
local init = nn.initializer

-- Linear: fan_in = in_features;std = gain(relu)/sqrt(fan_in)
local layer = nn.Linear{ in_features = 256, out_features = 4,
                         weight_attr = init.KaimingUniform{} }
local bound = math.sqrt(3.0) * math.sqrt(2.0) / math.sqrt(256.0)
local inside = true
for i = 1, 256 * 4 do
  if math.abs(layer.weight:item(i)) > bound then inside = false end
end
print("weight inside Kaiming bound:", inside)
