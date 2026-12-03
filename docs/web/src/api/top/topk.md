# paddle.topk

> 由 `tools/gen/gen_api_docs.lua` 从 `lua/paddle/top_ops.lua` 的 argrule schema 自动生成。**不要手改** —— 改 API 请改源码再重跑生成器。

`paddle.topk( x, [k], [axis], [largest], [sorted] )`

**参数**

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|
| `x` | `Tensor` | ✓ | `` | input tensor |
| `k` | `number` |  | `1` | top-k count |
| `axis` | `any` |  | `` | 1-based axis (omit = last dim) |
| `largest` | `boolean` |  | `true` | largest (true) or smallest (false) |
| `sorted` | `boolean` |  | `true` | return sorted |

## 代码示例

```lua
-- Example: paddle.topk
local paddle = require "paddle"

local x = paddle.full{ {1, 4}, 1.0 }
local topk = paddle.topk{ x = x, k = 2, axis = -1, sorted = true }
print(topk:shape())                                -- paddle.Size([1, 2])
```

