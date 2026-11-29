# paddle.nn.initializer.Uniform

> 由 `tools/gen/gen_api_docs.lua` 从 `lua/paddle/nn/initializer.lua` 的 argrule schema 自动生成。**不要手改** —— 改 API 请改源码再重跑生成器。

`paddle.nn.initializer.Uniform( [low], [high] )`

**参数**

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|
| `low` | `number` |  | `-1.0` | lower bound (uniform.py:196) |
| `high` | `number` |  | `1.0` | upper bound (uniform.py:197) |

## 代码示例

```lua
-- Example: paddle.nn.initializer.Uniform
local paddle = require "paddle"
local init = paddle.nn.initializer

local w = paddle.zeros{ 3, 3 }
init.Uniform{ low = -0.1, high = 0.1 }(w)
print("element inside [-0.1,0.1]:", math.abs(w:item(1)) <= 0.1)
```

