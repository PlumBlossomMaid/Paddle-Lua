# paddle.nn.LayerNorm

> 由 `tools/gen/gen_api_docs.lua` 从 `lua/paddle/nn/layers/norm.lua` 的 argrule schema 自动生成。**不要手改** —— 改 API 请改源码再重跑生成器。

`paddle.nn.LayerNorm{ normalized_shape, [epsilon], [elementwise_affine], [bias], [weight_attr], [bias_attr], [name] }`

**参数**

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|
| `normalized_shape` | `Union { number,
    table }` | ✓ | `` | normalised shape: int or {n1,n2,...} (the last n dims) |
| `epsilon` | `number` |  | `1e-5` | variance epsilon (norm.py:598) |
| `elementwise_affine` | `boolean` |  | `true` | False -> do not create weight/bias |
| `bias` | `boolean` |  | `true` | False -> do not create bias (weight may still be created) |
| `weight_attr` | `any` |  | `` | false = no weight; default Constant(1.0) |
| `bias_attr` | `any` |  | `` | false = no bias; default Constant(0.0) |
| `name` | `Optional { string }` |  | `` |  |

## 代码示例

```lua
-- Example: paddle.nn.LayerNorm
local paddle = require "paddle"
local nn = paddle.nn

local layer = nn.LayerNorm{ normalized_shape = 4 }
local x = paddle.full{ {2, 4}, 1.0 }
print(layer(x):shape())                     -- paddle.Size([2, 4])
```

