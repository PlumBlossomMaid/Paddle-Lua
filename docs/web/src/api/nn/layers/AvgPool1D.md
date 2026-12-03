# paddle.nn.AvgPool1D

> 由 `tools/gen/gen_api_docs.lua` 从 `lua/paddle/nn/layers/pooling.lua` 的 argrule schema 自动生成。**不要手改** —— 改 API 请改源码再重跑生成器。

`paddle.nn.AvgPool1D{ kernel_size, [stride], [padding], [exclusive], [ceil_mode], [name] }`

**参数**

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|
| `kernel_size` | `PoolLen` | ✓ | `` | pool window (int or {L}) |
| `stride` | `PoolLen` |  | `` | stride; nil = kernel_size (pooling.py:116) |
| `padding` | `any` |  | `0` | int / list / 'SAME' / 'VALID' (pooling.py:117) |
| `exclusive` | `boolean` |  | `true` | exclude padding in avg (pooling.py:118) |
| `ceil_mode` | `boolean` |  | `false` | ceil output shape (pooling.py:119) |
| `name` | `Optional { string }` |  | `` | optional layer name |

## 代码示例

```lua
-- Example: paddle.nn.AvgPool1D
local paddle = require "paddle"
local nn = paddle.nn

local layer = nn.AvgPool1D{ kernel_size = 2 }
local x = paddle.ones{ 1, 1, 4 }
print(layer(x):shape())                   -- paddle.Size([1, 1, 2])
```

