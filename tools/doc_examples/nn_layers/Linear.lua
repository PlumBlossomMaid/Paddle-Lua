-- Example: paddle.nn.Linear
local paddle = require "paddle"
local nn = paddle.nn

local layer = nn.Linear{ in_features = 4, out_features = 3 }

-- in-table positional form is equivalent: nn.Linear{4, 3}
local x = paddle.ones{ 2, 4 }     -- [batch, in_features]
local y = layer(x)                -- a layer instance is directly callable (same as layer:forward(x))
print(y:shape())                  -- paddle.Size({2, 3})

-- weights are registered as learnable parameters at construction
for _, p in layer:named_parameters() do
  print(p)                        -- weight / bias (param names; shapes in state_dict)
end
