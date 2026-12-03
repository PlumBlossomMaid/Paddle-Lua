# paddle.nn.functional.binary_cross_entropy_with_logits

> 由 `tools/gen/gen_api_docs.lua` 从 `lua/paddle/nn/functional.lua` 的 argrule schema 自动生成。**不要手改** —— 改 API 请改源码再重跑生成器。

`paddle.nn.functional.binary_cross_entropy_with_logits( logit, label, [weight], [reduction], [pos_weight] )`

**参数**

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|
| `logit` | `Tensor` | ✓ | `` | raw logits (pre-sigmoid) |
| `label` | `Tensor` | ✓ | `` | target, same shape, in [0,1] |
| `weight` | `Tensor` |  | `` | per-element rescale (loss.py:819); nil = none |
| `reduction` | `string` |  | `"mean"` | 'none' \| 'mean' \| 'sum' (loss.py:824) |
| `pos_weight` | `Tensor` |  | `` | positive-class weight (loss.py:821); nil = none |

## 代码示例

```lua
-- Example: paddle.nn.functional.binary_cross_entropy_with_logits
local paddle = require "paddle"
local F = paddle.nn.functional

local logits = paddle.full{ {2, 3}, 0.0 }   -- before sigmoid
local label = paddle.full{ {2, 3}, 1.0 }
local loss = F.binary_cross_entropy_with_logits{ logit = logits, label = label }
print(loss:ndim())                           -- 0
```

