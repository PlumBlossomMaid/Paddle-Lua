# paddle.nn.MaxPool3D

> 由 `tools/gen/gen_api_docs.lua` 从 `lua/paddle/nn/layers/pooling.lua` 的 argrule schema 自动生成。**不要手改** —— 改 API 请改源码再重跑生成器。

`paddle.nn.MaxPool3D{ kernel_size, [stride], [padding], [return_mask], [ceil_mode], [dilation], [data_format], [name] }`

**参数**

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|
| `kernel_size` | `PoolLen` | ✓ | `` | pool window (int or {D,H,W}) |
| `stride` | `PoolLen` |  | `` | stride; nil = kernel_size (pooling.py:940) |
| `padding` | `any` |  | `0` | int / list / 'SAME' / 'VALID' (pooling.py:941) |
| `return_mask` | `boolean` |  | `false` | also return max indices;NCDHW only (pooling.py:942) |
| `ceil_mode` | `boolean` |  | `false` | ceil output shape (pooling.py:943) |
| `dilation` | `PoolLen` |  | `1` | dilation (pooling.py:944) |
| `data_format` | `string` |  | `"NCDHW"` | 'NCDHW' or 'NDHWC' (pooling.py:945) |
| `name` | `Optional { string }` |  | `` | optional layer name |

## 代码示例

```lua
-- Example: paddle.nn.MaxPool3D
local paddle = require "paddle"
local nn = paddle.nn

local layer = nn.MaxPool3D{ kernel_size = 2 }
local x = paddle.ones{ 1, 1, 4, 4, 4 }
print(layer(x):shape())                   -- paddle.Size([1, 1, 2, 2, 2])
```

