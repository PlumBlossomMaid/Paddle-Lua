-- Example: paddle.nn.initializer.calculate_gain
local paddle = require "paddle"
local init = paddle.nn.initializer

local relu = init.calculate_gain{ nonlinearity = "relu" }
local tanh = init.calculate_gain{ nonlinearity = "tanh" }
local leaky = init.calculate_gain{ nonlinearity = "leaky_relu", param = 1.0 }

print("relu  ", relu)
print("tanh  ", tanh)
print("leaky ", leaky)
