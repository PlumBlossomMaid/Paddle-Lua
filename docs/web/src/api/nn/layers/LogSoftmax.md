# paddle.nn.LogSoftmax

> 由 `tools/gen/gen_api_docs.lua` 从 `lua/paddle/nn/layers/activation.lua` 的 argrule schema 自动生成。**不要手改** —— 改 API 请改源码再重跑生成器。

`paddle.nn.LogSoftmax{ [axis], [name] }`

**参数**

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|
| `axis` | `number` |  | `-1` | log-softmax axis, 1-based (activation.py:1690) |
| `name` | `Optional { string }` |  | `` |  |

## 代码示例

```lua
-- Example: paddle.nn.LogSoftmax
local paddle = require "paddle"
local nn = paddle.nn

local layer = nn.LogSoftmax{ axis = -1 }
local x = paddle.full{ {2, 3}, 1.0 }
print(layer(x):shape())                  -- paddle.Size({2, 3})
```

