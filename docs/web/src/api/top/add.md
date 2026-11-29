# paddle.add

> 由 `tools/gen/gen_api_docs.lua` 从 `lua/paddle/top_ops.lua` 的 argrule schema 自动生成。**不要手改** —— 改 API 请改源码再重跑生成器。

`paddle.add( x, y, [alpha] )`

**参数**

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|
| `x` | `Tensor` | ✓ | `` | first tensor |
| `y` | `Tensor` | ✓ | `` | second tensor (broadcast to x) |
| `alpha` | `number` |  | `1` | scale applied to y when not 1 (math.py:822) |

## 代码示例

```lua
-- Example: paddle.add
local paddle = require "paddle"

local x = paddle.full{ { 2 }, 1.0 }
local y = paddle.full{ { 2 }, 2.0 }

print("add:      ", paddle.add{ x, y }:item(1))
print("add alpha:", paddle.add{ x, y, alpha = 2 }:item(1))   -- 1 + 2*2
```

