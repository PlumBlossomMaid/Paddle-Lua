# paddle.nn.functional.smooth_l1_loss

> 由 `tools/gen/gen_api_docs.lua` 从 `lua/paddle/nn/functional.lua` 的 argrule schema 自动生成。**不要手改** —— 改 API 请改源码再重跑生成器。

`paddle.nn.functional.smooth_l1_loss( input, label, [reduction], [delta], [is_huber] )`

**参数**

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|
| `input` | `Tensor` | ✓ | `` | prediction (float32/64) |
| `label` | `Tensor` | ✓ | `` | target, same shape |
| `reduction` | `string` |  | `"mean"` | 'none' \| 'mean' \| 'sum' (loss.py:1251) |
| `delta` | `number` |  | `1.0` | huber threshold (loss.py:1186) |
| `is_huber` | `boolean` |  | `true` | False divides loss by delta (loss.py:1200) |

## 代码示例

```lua
-- Example: paddle.nn.functional.smooth_l1_loss
local paddle = require "paddle"
local F = paddle.nn.functional

local input = paddle.full{ {2, 3}, 1.0 }
local label = paddle.full{ {2, 3}, 0.0 }
local loss = F.smooth_l1_loss{ input = input, label = label }
print(loss:ndim())                      -- 0 (scalar, reduction=mean)
```

