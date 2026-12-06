# paddle.nn.functional.gumbel_softmax

> 由 `tools/gen/gen_api_docs.lua` 从 `lua/paddle/nn/functional.lua` 的 argrule schema 自动生成。**不要手改** —— 改 API 请改源码再重跑生成器。

`paddle.nn.functional.gumbel_softmax( x, [temperature], [hard], [axis] )`

**参数**

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|
| `x` | `Tensor` | ✓ | `` | logits tensor |
| `temperature` | `number` |  | `1.0` | softmax temperature (activation.py:1926) |
| `hard` | `boolean` |  | `false` | hard one-hot sample (activation.py:1927) |
| `axis` | `number` |  | `-1` | softmax axis, 1-based, negative from the end (C4) |

## 代码示例

```lua
-- Example: paddle.nn.functional.gumbel_softmax
local paddle = require "paddle"
local F = paddle.nn.functional

local x = paddle.full{ {2, 3}, 0.5 }
local y = F.gumbel_softmax{ x = x }    -- hard=false by default
print(y:shape())                        -- paddle.Size({2, 3})
```

