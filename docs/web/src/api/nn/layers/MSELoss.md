# paddle.nn.MSELoss

> 由 `tools/gen/gen_api_docs.lua` 从 `lua/paddle/nn/layers/loss.lua` 的 argrule schema 自动生成。**不要手改** —— 改 API 请改源码再重跑生成器。

`paddle.nn.MSELoss{ [reduction] }`

**参数**

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|
| `reduction` | `string` |  | `"mean"` | 'none' \| 'mean' \| 'sum' (loss.py:697) |

## 代码示例

```lua
-- Example: paddle.nn.MSELoss
local paddle = require "paddle"
local nn = paddle.nn

local criterion = nn.MSELoss{ reduction = "mean" }
local input = paddle.full{ {2, 3}, 1.0 }
local label = paddle.full{ {2, 3}, 0.0 }
local loss = criterion(input, label)
print(loss:ndim())                       -- 0 (scalar)
```

