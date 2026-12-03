# paddle.nn.functional.log_softmax

> 由 `tools/gen/gen_api_docs.lua` 从 `lua/paddle/nn/functional.lua` 的 argrule schema 自动生成。**不要手改** —— 改 API 请改源码再重跑生成器。

`paddle.nn.functional.log_softmax( x, [axis] )`

**参数**

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|
| `x` | `Tensor` | ✓ | `` | input tensor |
| `axis` | `number` |  | `-1` | log-softmax axis, 1-based, negative from the end (C4) |

## 代码示例

```lua
-- Example: paddle.nn.functional.log_softmax
local paddle = require "paddle"
local F = paddle.nn.functional

local x = paddle.full{ {2, 3}, 1.0 }
local y = F.log_softmax(x)                       -- along the last dim by default (axis=-1)
print(y:shape())                        -- paddle.Size([2, 3])
```

