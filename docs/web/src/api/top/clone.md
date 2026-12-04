# paddle.clone

> 由 `tools/gen/gen_api_docs.lua` 从 `lua/paddle/top_ops.lua` 的 argrule schema 自动生成。**不要手改** —— 改 API 请改源码再重跑生成器。

`paddle.clone( x )`

**参数**

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|
| `x` | `Tensor` | ✓ | `` | the tensor to copy |

## 代码示例

```lua
-- Example: paddle.clone -- also validated by tools/ci/check_doc_examples.lua
local paddle = require "paddle"

local x = paddle.ones{ 2, 3 }
local c = paddle.clone(x)          -- deep copy; stays in the graph
print(c:shape())                   -- paddle.Size([2, 3])
print(c:item(1))                   -- 1.0(1-based flat index)

-- the tensor method form is the same operation (clone == assign):
-- gradients flow back through the copy.
print(x:clone():shape())           -- paddle.Size([2, 3])
```

