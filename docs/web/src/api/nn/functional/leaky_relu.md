# paddle.nn.functional.leaky_relu

> 由 `tools/gen/gen_api_docs.lua` 从 `lua/paddle/nn/functional.lua` 的 argrule schema 自动生成。**不要手改** —— 改 API 请改源码再重跑生成器。

`paddle.nn.functional.leaky_relu( x, [negative_slope], [inplace] )`

**参数**

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|
| `x` | `Tensor` | ✓ | `` | input tensor |
| `negative_slope` | `number` |  | `0.01` | slope for x < 0 (Python default 0.01, activation.py:475) |
| `inplace` | `boolean` |  | `false` | in-place variant (generator M2) |

## 代码示例

```lua
-- Example: paddle.nn.functional.leaky_relu
local paddle = require "paddle"
local F = paddle.nn.functional

local x = paddle.full{ {2, 2}, 1.0 }   -- positive input, avoids log/sqrt domain issues
local y = F.leaky_relu(x)                       -- or table call F.leaky_relu{ x = x }
print(y:shape())                        -- paddle.Size([2, 2])
```

