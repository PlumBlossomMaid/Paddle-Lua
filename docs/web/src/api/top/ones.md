# paddle.ones

> 由 `tools/gen/gen_api_docs.lua` 从 `lua/paddle/top_ops.lua` 的 argrule schema 自动生成。**不要手改** —— 改 API 请改源码再重跑生成器。

`paddle.ones( shape, [dtype] )`

**参数**

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|
| `shape` | `list<number>` | ✓ | `` | output shape |
| `dtype` | `dtype` |  | `` | dtype (object or name), default float32 |

## 代码示例

```lua
-- Example: paddle.ones
local paddle = require "paddle"

local x = paddle.ones{ 2, 3 }
print(x:shape())     -- paddle.Size({2, 3})
print(x:item(1))     -- 1.0
```

