# paddle.nn.Softmax

> 由 `tools/gen/gen_api_docs.lua` 从 `lua/paddle/nn/layers/activation.lua` 的 argrule schema 自动生成。**不要手改** —— 改 API 请改源码再重跑生成器。

`paddle.nn.Softmax{ [axis], [name] }`

**参数**

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|
| `axis` | `number` |  | `-1` | softmax axis, 1-based (activation.py:1628) |
| `name` | `Optional { string }` |  | `` |  |

## 代码示例

```lua
-- Example: paddle.nn.Softmax
local paddle = require "paddle"
local nn = paddle.nn

local layer = nn.Softmax{ axis = -1 }   -- along the last dim
local x = paddle.full{ {2, 3}, 1.0 }
print(layer(x):shape())                  -- paddle.Size({2, 3})
```

