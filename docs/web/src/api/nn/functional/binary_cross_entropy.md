# paddle.nn.functional.binary_cross_entropy

> 由 `tools/gen/gen_api_docs.lua` 从 `lua/paddle/nn/functional.lua` 的 argrule schema 自动生成。**不要手改** —— 改 API 请改源码再重跑生成器。

`paddle.nn.functional.binary_cross_entropy( input, label, [weight], [reduction] )`

**参数**

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|
| `input` | `Tensor` | ✓ | `` | probabilities (sigmoid output), in [0,1] |
| `label` | `Tensor` | ✓ | `` | target, same shape, in [0,1] |
| `weight` | `Tensor` |  | `` | per-element rescale (loss.py:646); nil = none |
| `reduction` | `string` |  | `"mean"` | 'none' \| 'mean' \| 'sum' (loss.py:651) |

## 代码示例

```lua
-- Example: paddle.nn.functional.binary_cross_entropy
local paddle = require "paddle"
local F = paddle.nn.functional

local input = paddle.full{ {2, 3}, 0.5 }   -- probability after sigmoid
local label = paddle.full{ {2, 3}, 1.0 }
local loss = F.binary_cross_entropy{ input = input, label = label }
print(loss:ndim())                          -- 0
```

