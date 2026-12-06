# paddle.nn.AdaptiveAvgPool2D

> 由 `tools/gen/gen_api_docs.lua` 从 `lua/paddle/nn/layers/pooling.lua` 的 argrule schema 自动生成。**不要手改** —— 改 API 请改源码再重跑生成器。

`paddle.nn.AdaptiveAvgPool2D{ output_size, [data_format], [name] }`

**参数**

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|
| `output_size` | `PoolLen` | ✓ | `` | target {H,W} (int = both) |
| `data_format` | `string` |  | `"NCHW"` | 'NCHW' or 'NHWC' (pooling.py:1115) |
| `name` | `Optional { string }` |  | `` | optional layer name |

## 代码示例

```lua
-- Example: paddle.nn.AdaptiveAvgPool2D
local paddle = require "paddle"
local nn = paddle.nn

local layer = nn.AdaptiveAvgPool2D{ output_size = 2 }
local x = paddle.ones{ 1, 1, 4, 4 }
print(layer(x):shape())                   -- paddle.Size({1, 1, 2, 2})
```

