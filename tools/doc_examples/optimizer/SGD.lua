-- Example: paddle.optimizer.SGD
local paddle = require "paddle"
local nn = paddle.nn

local net = nn.Linear{ in_features = 2, out_features = 1 }
local opt = paddle.optimizer.SGD{
  parameters = net:parameters(),   -- pl.List of Tensor (learnable params)
  learning_rate = 0.1,
}

-- one training step: forward -> backward -> step -> clear_grad
local x = paddle.ones{ 1, 2 }
local y = net(x)
y:backward()
opt:step()
opt:clear_grad()
print("sgd step done")
