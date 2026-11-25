-- Example: paddle.nn.Sequential
-- 位置构造:按顺序传入层(forward 依次执行),不用 add。
local paddle = require "paddle"
local nn = paddle.nn

local net = nn.Sequential{
  nn.Linear{ in_features = 4, out_features = 8 },
  nn.ReLU{},
  nn.Linear{ in_features = 8, out_features = 2 },
}

local x = paddle.ones{ 2, 4 }
print(net(x):shape())                   -- {2, 2}
