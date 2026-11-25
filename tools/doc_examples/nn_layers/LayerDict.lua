-- Example: paddle.nn.LayerDict
local paddle = require "paddle"
local nn = paddle.nn

local md = nn.LayerDict{}
md["act"] = nn.ReLU{}                    -- 按名登记子层
print(md:len())                          -- 1
