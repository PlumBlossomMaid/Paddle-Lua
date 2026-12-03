# paddle.nn.functional.rrelu

> 由 `tools/gen/gen_api_docs.lua` 从 `lua/paddle/nn/functional.lua` 的 argrule schema 自动生成。**不要手改** —— 改 API 请改源码再重跑生成器。

`paddle.nn.functional.rrelu( x, [lower], [upper], [training], [inplace] )`

**参数**

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|
| `x` | `Tensor` | ✓ | `` | input tensor |
| `lower` | `number` |  | `1 / 8` | lower bound (activation.py:672) |
| `upper` | `number` |  | `1 / 3` | upper bound (activation.py:673) |
| `training` | `boolean` |  | `true` | train mode; is_test = not training (activation.py:777) |
| `inplace` | `boolean` |  | `false` | in-place variant (generator M2) |

## 代码示例

```lua
-- Example: paddle.nn.functional.rrelu
local paddle = require "paddle"
local F = paddle.nn.functional

local x = paddle.full{ {2, 2}, 1.0 }   -- positive input, avoids log/sqrt domain issues
local y = F.rrelu(x)                       -- or table call F.rrelu{ x = x }
print(y:shape())                        -- paddle.Size([2, 2])
```

