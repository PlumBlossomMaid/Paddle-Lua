-- Example: paddle.nn.Sequential
-- positional construction: pass layers in order (forward runs them in sequence); no add needed.
local paddle = require "paddle"
local nn = paddle.nn

local net = nn.Sequential{
  nn.Linear{ in_features = 4, out_features = 8 },
  nn.ReLU{},
  nn.Linear{ in_features = 8, out_features = 2 },
}

local x = paddle.ones{ 2, 4 }
print(net(x):shape())                   -- paddle.Size({2, 2})
