# paddle.nn.initializer.KaimingNormal

> 由 `tools/gen/gen_api_docs.lua` 从 `lua/paddle/nn/initializer.lua` 的 argrule schema 自动生成。**不要手改** —— 改 API 请改源码再重跑生成器。

`paddle.nn.initializer.KaimingNormal( [fan_in], [negative_slope], [nonlinearity], [mode] )`

**参数**

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|
| `fan_in` | `number` |  | `` | explicit fan_in, nil = infer (kaiming.py:326) |
| `negative_slope` | `number` |  | `0.0` | leaky_relu slope (kaiming.py:327) |
| `nonlinearity` | `string` |  | `"relu"` | activation name for the gain table (kaiming.py:328) |
| `mode` | `string` |  | `"fan_in"` | 'fan_in' or 'fan_out' (kaiming.py:329) |

## 代码示例

```lua
-- Example: paddle.nn.initializer.KaimingNormal
local paddle = require "paddle"
local nn = paddle.nn
local init = nn.initializer

local conv = nn.Conv2D{ in_channels = 3, out_channels = 8, kernel_size = 3,
                        weight_attr = init.KaimingNormal{} }
-- std = gain(relu) / sqrt(fan_in) = sqrt(2) / sqrt(27)
print("weight:", conv.weight:shape())
```

