# paddle.nn.functional.layer_norm

> 由 `tools/gen/gen_api_docs.lua` 从 `lua/paddle/nn/functional.lua` 的 argrule schema 自动生成。**不要手改** —— 改 API 请改源码再重跑生成器。

`paddle.nn.functional.layer_norm( x, normalized_shape, [weight], [bias], [epsilon] )`

**参数**

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|
| `x` | `Tensor` | ✓ | `` | input tensor (bf16/f16/f32/f64) |
| `normalized_shape` | `Union { number,
    table }` | ✓ | `` | 1-based axis range closed interval {start,end} or a single-axis int (normalise to the tail) |
| `weight` | `Tensor` |  | `` | per-element gain (norm.py:356); nil = identity |
| `bias` | `Tensor` |  | `` | per-element shift (norm.py:357); nil = zero |
| `epsilon` | `number` |  | `1e-5` | variance epsilon (norm.py:358) |

## 代码示例

```lua
-- Example: paddle.nn.functional.layer_norm
local paddle = require "paddle"
local F = paddle.nn.functional

local x = paddle.full{ {2, 4}, 1.0 }
local y = F.layer_norm{ x = x, normalized_shape = 4 }
print(y:shape())                        -- paddle.Size([2, 4])
```

