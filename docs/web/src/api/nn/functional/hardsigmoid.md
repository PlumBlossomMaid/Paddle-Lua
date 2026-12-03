# paddle.nn.functional.hardsigmoid

> 由 `tools/gen/gen_api_docs.lua` 从 `lua/paddle/nn/functional.lua` 的 argrule schema 自动生成。**不要手改** —— 改 API 请改源码再重跑生成器。

`paddle.nn.functional.hardsigmoid( x, [slope], [offset], [inplace] )`

**参数**

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|
| `x` | `Tensor` | ✓ | `` | input tensor |
| `slope` | `number` |  | `0.1666667` | hardsigmoid slope (activation.py:328) |
| `offset` | `number` |  | `0.5` | hardsigmoid offset (activation.py:329) |
| `inplace` | `boolean` |  | `false` | in-place variant (generator M2) |

## 代码示例

```lua
-- Example: paddle.nn.functional.hardsigmoid
local paddle = require "paddle"
local F = paddle.nn.functional

local x = paddle.full{ {2, 2}, 1.0 }   -- positive input, avoids log/sqrt domain issues
local y = F.hardsigmoid(x)                       -- or table call F.hardsigmoid{ x = x }
print(y:shape())                        -- paddle.Size([2, 2])
```

