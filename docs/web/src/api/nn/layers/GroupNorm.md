# paddle.nn.GroupNorm

> 由 `tools/gen/gen_api_docs.lua` 从 `lua/paddle/nn/layers/norm.lua` 的 argrule schema 自动生成。**不要手改** —— 改 API 请改源码再重跑生成器。

`paddle.nn.GroupNorm{ num_groups, num_channels, [epsilon], [affine], [weight_attr], [bias_attr], [data_format], [name] }`

**参数**

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|
| `num_groups` | `number` | ✓ | `` | number of groups (norm.py:426) |
| `num_channels` | `number` | ✓ | `` | channel count C (norm.py:426) |
| `epsilon` | `number` |  | `1e-5` | variance epsilon (norm.py:426) |
| `affine` | `boolean` |  | `true` | False -> do not create weight/bias |
| `weight_attr` | `any` |  | `` | false = no scale; default Constant(1.0) |
| `bias_attr` | `any` |  | `` | false = no shift; default Constant(0.0) |
| `data_format` | `string` |  | `"NCHW"` | 'NCL'/'NCHW'/'NCDHW'/'NLC'/'NHWC'/'NDHWC' |
| `name` | `Optional { string }` |  | `` |  |

## 代码示例

```lua
-- Example: paddle.nn.GroupNorm
local paddle = require "paddle"
local nn = paddle.nn

local layer = nn.GroupNorm{ num_groups = 2, num_channels = 4 }
local x = paddle.full{ {2, 4}, 1.0 }
print(layer(x):shape())                     -- paddle.Size([2, 4])
```

