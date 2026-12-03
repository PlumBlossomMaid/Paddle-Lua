# paddle.nn.CrossEntropyLoss

> 由 `tools/gen/gen_api_docs.lua` 从 `lua/paddle/nn/layers/loss.lua` 的 argrule schema 自动生成。**不要手改** —— 改 API 请改源码再重跑生成器。

`paddle.nn.CrossEntropyLoss{ [weight], [ignore_index], [reduction], [soft_label], [axis], [use_softmax], [label_smoothing] }`

**参数**

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|
| `weight` | `any` |  | `` | class weights (v2, functional raises) |
| `ignore_index` | `number` |  | `-100` | class id to ignore, 1-based (C4, nn.md sec.3) |
| `reduction` | `string` |  | `"mean"` | 'none' \| 'mean' \| 'sum' (loss.py:498) |
| `soft_label` | `boolean` |  | `false` | one-hot target (v2, functional raises) |
| `axis` | `number` |  | `-1` | class axis, 1-based (C4) |
| `use_softmax` | `boolean` |  | `true` | softmax inside (loss.py:501) |
| `label_smoothing` | `number` |  | `0.0` | smoothing epsilon (v2, functional raises) |

## 代码示例

```lua
-- Example: paddle.nn.CrossEntropyLoss
local paddle = require "paddle"
local nn = paddle.nn

local criterion = nn.CrossEntropyLoss{ reduction = "mean" }   -- all ctor params optional
local logits = paddle.full{ {2, 3}, 0.5 }                     -- [N, C]
local label = paddle.full{ {2}, 1, "int64" }                 -- 1-based class id
local loss = criterion(logits, label)
print(loss:ndim())                                           -- 0 (scalar)
```

