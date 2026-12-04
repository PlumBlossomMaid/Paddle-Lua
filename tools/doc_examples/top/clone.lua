-- Example: paddle.clone -- also validated by tools/ci/check_doc_examples.lua
local paddle = require "paddle"

local x = paddle.ones{ 2, 3 }
local c = paddle.clone(x)          -- deep copy; stays in the graph
print(c:shape())                   -- paddle.Size([2, 3])
print(c:item(1))                   -- 1.0(1-based flat index)

-- the tensor method form is the same operation (clone == assign):
-- gradients flow back through the copy.
print(x:clone():shape())           -- paddle.Size([2, 3])
