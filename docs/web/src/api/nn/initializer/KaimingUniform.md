# paddle.nn.initializer.KaimingUniform

> 由 `tools/gen/gen_api_docs.lua` 从 `lua/paddle/nn/initializer.lua` 的 argrule schema 自动生成。**不要手改** —— 改 API 请改源码再重跑生成器。

`paddle.nn.initializer.KaimingUniform( [fan_in], [negative_slope], [nonlinearity], [mode] )`

**参数**

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|
| `fan_in` | `number` |  | `` | explicit fan_in, nil = infer (kaiming.py:381) |
| `negative_slope` | `number` |  | `0.0` | leaky_relu slope (kaiming.py:382) |
| `nonlinearity` | `string` |  | `"relu"` | activation name for the gain table (kaiming.py:383) |
| `mode` | `string` |  | `"fan_in"` | 'fan_in' or 'fan_out' (kaiming.py:384) |

## 代码示例

```lua
-- Example: paddle.nn.initializer.KaimingUniform
local paddle = require "paddle"
local nn = paddle.nn
local init = nn.initializer

-- Linear: fan_in = in_features;std = gain(relu)/sqrt(fan_in)
local layer = nn.Linear{ in_features = 256, out_features = 4,
                         weight_attr = init.KaimingUniform{} }
local bound = math.sqrt(3.0) * math.sqrt(2.0) / math.sqrt(256.0)
local inside = true
for i = 1, 256 * 4 do
  if math.abs(layer.weight:item(i)) > bound then inside = false end
end
print("weight inside Kaiming bound:", inside)
```

