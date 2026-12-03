-- Example: paddle.nn.LayerDict
local paddle = require "paddle"
local nn = paddle.nn

local md = nn.LayerDict{}
md["act"] = nn.ReLU{}                    -- register a sublayer by name
print(md:len())                          -- 1
