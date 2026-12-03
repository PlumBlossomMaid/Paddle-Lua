# paddle.nn.functional.mse_loss

> 由 `tools/gen/gen_api_docs.lua` 从 `lua/paddle/nn/functional.lua` 的 argrule schema 自动生成。**不要手改** —— 改 API 请改源码再重跑生成器。

`paddle.nn.functional.mse_loss( input, label, [reduction] )`

**参数**

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|
| `input` | `Tensor` | ✓ | `` | prediction (float32/64) |
| `label` | `Tensor` | ✓ | `` | target, same shape |
| `reduction` | `string` |  | `"mean"` | 'none' \| 'mean' \| 'sum' (loss.py:2046) |

## 代码示例

```lua
-- Example: paddle.nn.functional.mse_loss
local paddle = require "paddle"
local F = paddle.nn.functional

local input = paddle.full{ {2, 3}, 1.0 }
local label = paddle.full{ {2, 3}, 0.0 }
local loss = F.mse_loss{ input = input, label = label }
print(loss:ndim())                      -- 0 (scalar, reduction=mean)
```

