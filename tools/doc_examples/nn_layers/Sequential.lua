-- Example: paddle.nn.Sequential
local paddle = require "paddle"
local nn = paddle.nn

local net = nn.Sequential{}
net:add(nn.Linear{ in_features = 4, out_features = 8 })
net:add(nn.ReLU{})
net:add(nn.Linear{ in_features = 8, out_features = 2 })

local x = paddle.ones{ 2, 4 }
print(net(x):shape())                   -- {2, 2}
