# paddle.nn.SmoothL1Loss

> 由 `tools/gen/gen_api_docs.lua` 从 `lua/paddle/nn/layers/loss.lua` 的 argrule schema 自动生成。**不要手改** —— 改 API 请改源码再重跑生成器。

`paddle.nn.SmoothL1Loss{ [reduction], [delta], [is_huber] }`

**参数**

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|
| `reduction` | `string` |  | `"mean"` | 'none' \| 'mean' \| 'sum' (loss.py:1636) |
| `delta` | `number` |  | `1.0` | huber threshold (loss.py:1637) |
| `is_huber` | `boolean` |  | `true` | False divides loss by delta (loss.py:1638) |

## 代码示例

```lua
-- Example: paddle.nn.SmoothL1Loss
local paddle = require "paddle"
local nn = paddle.nn

local criterion = nn.SmoothL1Loss{ reduction = "mean" }
local input = paddle.full{ {2, 3}, 1.0 }
local label = paddle.full{ {2, 3}, 0.0 }
local loss = criterion(input, label)
print(loss:ndim())                       -- 0
```

