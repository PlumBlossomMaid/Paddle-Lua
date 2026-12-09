# paddle.argmax

> 由 `tools/gen/gen_api_docs.lua` 从 `lua/paddle/top_ops.lua` 的 argrule schema 自动生成。**不要手改** —— 改 API 请改源码再重跑生成器。

`paddle.argmax( x, [axis], [keepdims], [flatten], [dtype] )`

**参数**

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|
| `x` | `Tensor` | ✓ | `` | input tensor |
| `axis` | `any` |  | `` | 1-based axis (omit for flatten->single index) |
| `keepdims` | `boolean` |  | `false` | keep reduced dims as size-1 |
| `flatten` | `boolean` |  | `false` | flatten then argmax (single index) |
| `dtype` | `dtype` |  | `` | index dtype (object or name, default int64) |

## 代码示例

```lua
-- Example: paddle.argmax
local paddle = require "paddle"

local x = paddle.full{ {2, 3}, 1.0 }
-- index of the max value along axis (1-based) (note: the returned index is also 1-based)
local idx = paddle.argmax{ x = x, axis = 2 }
print(idx:shape())                                 -- paddle.Size({2, 1})
```

