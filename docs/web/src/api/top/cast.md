# paddle.cast

> 由 `tools/gen/gen_api_docs.lua` 从 `lua/paddle/top_ops.lua` 的 argrule schema 自动生成。**不要手改** —— 改 API 请改源码再重跑生成器。

`paddle.cast( x, dtype )`

**参数**

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|
| `x` | `Tensor` | ✓ | `` | input tensor |
| `dtype` | `dtype` | ✓ | `` | target dtype (object or name) |

## 代码示例

```lua
-- Example: paddle.cast
local paddle = require "paddle"

local x = paddle.full{ {2, 2}, 1.0 }             -- float32 by default
local y = paddle.cast{ x, "float64" }            -- change dtype
print(y.dtype)                                  -- float64
```

