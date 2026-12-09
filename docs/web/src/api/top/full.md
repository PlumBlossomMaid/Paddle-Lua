# paddle.full

> 由 `tools/gen/gen_api_docs.lua` 从 `lua/paddle/top_ops.lua` 的 argrule schema 自动生成。**不要手改** —— 改 API 请改源码再重跑生成器。

`paddle.full( shape, fill_value, [dtype] )`

**参数**

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|
| `shape` | `list<number>` | ✓ | `` | output shape |
| `fill_value` | `number` | ✓ | `` | constant fill value |
| `dtype` | `dtype` |  | `` | dtype (object or name), default float32 |

## 代码示例

```lua
-- Example: paddle.full
local paddle = require "paddle"

local x = paddle.full{ {2, 2}, 7.0 }   -- in-table positional: shape, fill_value
print(x:shape())                        -- paddle.Size({2, 2})
print(x:item(1))                        -- 7.0
```

