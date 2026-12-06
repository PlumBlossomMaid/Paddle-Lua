# paddle.nn.functional.thresholded_relu

> 由 `tools/gen/gen_api_docs.lua` 从 `lua/paddle/nn/functional.lua` 的 argrule schema 自动生成。**不要手改** —— 改 API 请改源码再重跑生成器。

`paddle.nn.functional.thresholded_relu( x, [threshold], [value] )`

**参数**

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|
| `x` | `Tensor` | ✓ | `` | input tensor |
| `threshold` | `number` |  | `1.0` | activation threshold (activation.py:1654) |
| `value` | `number` |  | `0.0` | output value below threshold (activation.py:1655) |

## 代码示例

```lua
-- Example: paddle.nn.functional.thresholded_relu
local paddle = require "paddle"
local F = paddle.nn.functional

local x = paddle.full{ {2, 2}, 1.0 }   -- positive input, avoids log/sqrt domain issues
local y = F.thresholded_relu(x)                       -- or table call F.thresholded_relu{ x = x }
print(y:shape())                        -- paddle.Size({2, 2})
```

