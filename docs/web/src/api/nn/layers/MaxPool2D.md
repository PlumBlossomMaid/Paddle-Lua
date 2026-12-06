# paddle.nn.MaxPool2D

> 由 `tools/gen/gen_api_docs.lua` 从 `lua/paddle/nn/layers/pooling.lua` 的 argrule schema 自动生成。**不要手改** —— 改 API 请改源码再重跑生成器。

`paddle.nn.MaxPool2D{ kernel_size, [stride], [padding], [return_mask], [ceil_mode], [dilation], [data_format], [name] }`

**参数**

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|
| `kernel_size` | `PoolLen` | ✓ | `` | pool window (int or {H,W}) |
| `stride` | `PoolLen` |  | `` | stride; nil = kernel_size (pooling.py:817) |
| `padding` | `any` |  | `0` | int / list / 'SAME' / 'VALID' (pooling.py:818) |
| `return_mask` | `boolean` |  | `false` | also return max indices (pooling.py:819) |
| `ceil_mode` | `boolean` |  | `false` | ceil output shape (pooling.py:820) |
| `dilation` | `PoolLen` |  | `1` | dilation (pooling.py:821) |
| `data_format` | `string` |  | `"NCHW"` | 'NCHW' or 'NHWC' (pooling.py:822) |
| `name` | `Optional { string }` |  | `` | optional layer name |

## 代码示例

```lua
-- Example: paddle.nn.MaxPool2D
local paddle = require "paddle"
local nn = paddle.nn

local pool = nn.MaxPool2D{ kernel_size = 2 }
local x = paddle.ones{ 1, 1, 4, 4 }
local y = pool(x)
print(y:shape())                         -- paddle.Size({1, 1, 2, 2})
```

