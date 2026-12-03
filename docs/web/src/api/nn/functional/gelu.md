# paddle.nn.functional.gelu

> 由 `tools/gen/gen_api_docs.lua` 从 `lua/paddle/nn/functional.lua` 的 argrule schema 自动生成。**不要手改** —— 改 API 请改源码再重跑生成器。

`paddle.nn.functional.gelu( x, [approximate] )`

**参数**

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|
| `x` | `Tensor` | ✓ | `` | input tensor |
| `approximate` | `boolean` |  | `false` | use tanh approximation (yaml default false, ops.yaml:2579) |

## 代码示例

```lua
-- Example: paddle.nn.functional.gelu
local paddle = require "paddle"
local F = paddle.nn.functional

local x = paddle.full{ {2, 2}, 1.0 }   -- positive input, avoids log/sqrt domain issues
local y = F.gelu(x)                       -- or table call F.gelu{ x = x }
print(y:shape())                        -- paddle.Size([2, 2])
```

