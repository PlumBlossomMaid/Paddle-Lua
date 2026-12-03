-- Example: paddle.zeros -- also validated by tools/ci/check_doc_examples.lua
local paddle = require "paddle"

local x = paddle.zeros{ 2, 3 }
print(x:shape())   -- paddle.Size([2, 3])
print(x:ndim())    -- 2
print(x:item(1))   -- 0.0(1-based flat index)
