# paddle.nn.initializer.calculate_gain

> 由 `tools/gen/gen_api_docs.lua` 从 `lua/paddle/nn/initializer.lua` 的 argrule schema 自动生成。**不要手改** —— 改 API 请改源码再重跑生成器。

`paddle.nn.initializer.calculate_gain( nonlinearity, [param] )`

**参数**

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|
| `nonlinearity` | `string` | ✓ | `` | activation name (initializer.py:154) |
| `param` | `number` |  | `0.01` | negative slope, only used by leaky_relu (initializer.py:204) |

## 代码示例

```lua
-- Example: paddle.nn.initializer.calculate_gain
local paddle = require "paddle"
local init = paddle.nn.initializer

local relu = init.calculate_gain{ nonlinearity = "relu" }
local tanh = init.calculate_gain{ nonlinearity = "tanh" }
local leaky = init.calculate_gain{ nonlinearity = "leaky_relu", param = 1.0 }

print("relu  ", relu)
print("tanh  ", tanh)
print("leaky ", leaky)
```

