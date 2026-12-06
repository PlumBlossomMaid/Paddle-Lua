# paddle.subtract

> 由 `tools/gen/gen_api_docs.lua` 从 `lua/paddle/top_ops.lua` 的 argrule schema 自动生成。**不要手改** —— 改 API 请改源码再重跑生成器。

`paddle.subtract( x, y, [alpha] )`

**参数**

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|
| `x` | `Tensor` | ✓ | `` | first tensor |
| `y` | `Tensor` | ✓ | `` | second tensor (broadcast to x) |
| `alpha` | `number` |  | `1` | scale applied to y when not 1 (math.py:988) |

## 代码示例

```lua
-- Example: paddle.subtract
-- element-wise subtract (element-wise, both operands are Tensors; a scalar operand joins via broadcast)
local paddle = require "paddle"

local a = paddle.full{ {2, 2}, 5.0 }
local x = paddle.full{ {2, 2}, 3.0 }
local y = paddle.subtract{ a, x }
print(y:shape())                     -- paddle.Size({2, 2})
```

