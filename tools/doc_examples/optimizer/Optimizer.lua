-- Example: paddle.optimizer.Optimizer (base class)
-- Optimizer is the base class of all optimizers (SGD/Adam/Momentum inherit it);
-- in practice construct a subclass directly. This shows the public methods on the base class:
local paddle = require "paddle"
local nn = paddle.nn

local net = nn.Linear{ in_features = 2, out_features = 1 }
local opt = paddle.optimizer.SGD{ parameters = net:parameters(), learning_rate = 0.1 }

-- step / clear_grad have the same semantics on every optimizer (base-class contract)
local x = paddle.ones{ 1, 2 }
net(x):backward()
opt:step()
opt:clear_grad()
print("base-class contract: step + clear_grad")
