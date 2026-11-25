-- Example: paddle.optimizer.SGD
local paddle = require "paddle"
local nn = paddle.nn

local net = nn.Linear{ in_features = 2, out_features = 1 }
local opt = paddle.optimizer.SGD{
  parameters = net:parameters(),   -- pl.List of Tensor(可学习参数)
  learning_rate = 0.1,
}

-- 一步训练:前向 -> 反向 -> step -> clear_grad
local x = paddle.ones{ 1, 2 }
local y = net(x)
y:backward()
opt:step()
opt:clear_grad()
print("sgd step done")
