-- Example: paddle.nn.Linear
local paddle = require "paddle"
local nn = paddle.nn

local layer = nn.Linear{ in_features = 4, out_features = 3 }

-- 表内位置形态等价:nn.Linear{4, 3}
local x = paddle.ones{ 2, 4 }     -- [batch, in_features]
local y = layer(x)                -- 层实例可直接调用(等价 layer:forward(x))
print(y:shape())                  -- {2, 3}

-- 权重在构造时注册为可学习参数
for _, p in layer:named_parameters() do
  print(p)                        -- weight / bias(参数名,形状见 state_dict)
end
