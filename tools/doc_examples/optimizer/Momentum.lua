-- Example: paddle.optimizer.Momentum
local paddle = require "paddle"
local nn = paddle.nn

local net = nn.Linear{ in_features = 2, out_features = 1 }
local opt = paddle.optimizer.Momentum{
  parameters = net:parameters(),
  learning_rate = 0.01,
  momentum = 0.9,
}

local x = paddle.ones{ 1, 2 }
local y = net(x)
y:backward()
opt:step()
opt:clear_grad()
print("momentum step done")
