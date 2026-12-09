# paddle.sum

> 由 `tools/gen/gen_api_docs.lua` 从 `lua/paddle/top_ops.lua` 的 argrule schema 自动生成。**不要手改** —— 改 API 请改源码再重跑生成器。

`paddle.sum( x, [axis], [dtype], [keepdim] )`

**参数**

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|
| `x` | `Tensor` | ✓ | `` | input tensor |
| `axis` | `any` |  | `` | 1-based axis or axis list; omit for full reduce |
| `dtype` | `dtype` |  | `` | dtype (object or name) (optional downcast) |
| `keepdim` | `boolean` |  | `false` | keep reduced dims as size-1 |

## 代码示例

```lua
-- Example: paddle.sum
local paddle = require "paddle"

local x = paddle.full{ {2, 3}, 1.0 }
local s = paddle.sum{ x }              -- full reduction -> 0-d Tensor
print(s.ndim)                        -- 0
print(s:item())                        -- 6.0 (every element is 1)

-- with an axis (1-based): sum over dim 1 -> shape {3}
local r = paddle.sum{ x = x, axis = 1, keepdim = false }
print(r:shape())                       -- paddle.Size({3})
```

