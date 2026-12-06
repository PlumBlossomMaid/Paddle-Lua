# paddle.mean

> 由 `tools/gen/gen_api_docs.lua` 从 `lua/paddle/top_ops.lua` 的 argrule schema 自动生成。**不要手改** —— 改 API 请改源码再重跑生成器。

`paddle.mean( x, [axis], [keepdim] )`

**参数**

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|
| `x` | `Tensor` | ✓ | `` | input tensor |
| `axis` | `any` |  | `` | 1-based axis or axis list; omit for full reduce |
| `keepdim` | `boolean` |  | `false` | keep reduced dims as size-1 |

## 代码示例

```lua
-- Example: paddle.mean
local paddle = require "paddle"

local x = paddle.full{ {2, 3}, 1.0 }
local m = paddle.mean{ x }                        -- full mean -> 0-d
print(m:item())                                    -- 1.0

local axis_mean = paddle.mean{ x = x, axis = 1, keepdim = false }
print(axis_mean:shape())                           -- paddle.Size({3})
```

