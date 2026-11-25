-- Example: paddle.optimizer.Optimizer(基类)
-- Optimizer 是所有优化器的基类(SGD/Adam/Momentum 继承它);
-- 实际使用请直接构造子类。这里展示基类上的公共方法:
local paddle = require "paddle"
local nn = paddle.nn

local net = nn.Linear{ in_features = 2, out_features = 1 }
local opt = paddle.optimizer.SGD{ parameters = net:parameters(), learning_rate = 0.1 }

-- step / clear_grad 在所有优化器上语义一致(基类契约)
local x = paddle.ones{ 1, 2 }
net(x):backward()
opt:step()
opt:clear_grad()
print("base-class contract: step + clear_grad")
