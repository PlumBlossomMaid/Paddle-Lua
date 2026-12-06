# paddle.log10

> 由 `tools/gen/gen_api_docs.lua` 从 `lua/paddle/top_ops.lua` 的 argrule schema 自动生成。**不要手改** —— 改 API 请改源码再重跑生成器。

`paddle.log10( x )`

**参数**

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|
| `x` | `Tensor` | ✓ | `` | input tensor |

## 代码示例

```lua
-- Example: paddle.log10
-- base-10 logarithm (element-wise, input must be a Tensor)
local paddle = require "paddle"

local x = paddle.full{ {2, 2}, 100.0 }
local y = paddle.log10{ x }
print(y:shape())                     -- paddle.Size({2, 2})
```

