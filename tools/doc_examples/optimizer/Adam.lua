-- Example: paddle.optimizer.Adam
local paddle = require "paddle"
local nn = paddle.nn

local net = nn.Linear{ in_features = 2, out_features = 1 }
local opt = paddle.optimizer.Adam{
  parameters = net:parameters(),
  learning_rate = 0.001,     -- beta1/beta2/epsilon match the Python defaults
}

local x = paddle.ones{ 1, 2 }
local y = net(x)
y:backward()
opt:step()
opt:clear_grad()
print("adam step done")
