# paddle.concat

> 由 `tools/gen/gen_api_docs.lua` 从 `lua/paddle/top_ops.lua` 的 argrule schema 自动生成。**不要手改** —— 改 API 请改源码再重跑生成器。

`paddle.concat( x, [axis] )`

**参数**

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|
| `x` | `list` | ✓ | `` | 1-based list of tensors to concatenate |
| `axis` | `number` |  | `` | 1-based concat axis (omit = first dim) |

## 代码示例

```lua
-- Example: paddle.concat
local paddle = require "paddle"

local a = paddle.full{ {2, 2}, 1.0 }
local b = paddle.full{ {2, 2}, 2.0 }
local c = paddle.concat{ { a, b } }               -- concatenate along axis=1 (default, the first dim)
print(c:shape())                                   -- paddle.Size([4, 2])
```

