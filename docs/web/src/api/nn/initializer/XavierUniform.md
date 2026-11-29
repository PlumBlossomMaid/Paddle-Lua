# paddle.nn.initializer.XavierUniform

> 由 `tools/gen/gen_api_docs.lua` 从 `lua/paddle/nn/initializer.lua` 的 argrule schema 自动生成。**不要手改** —— 改 API 请改源码再重跑生成器。

`paddle.nn.initializer.XavierUniform( [fan_in], [fan_out], [gain] )`

**参数**

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|
| `fan_in` | `number` |  | `` | explicit fan_in, nil = infer from shape (xavier.py:430) |
| `fan_out` | `number` |  | `` | explicit fan_out, nil = infer (xavier.py:431) |
| `gain` | `number` |  | `1.0` | scaling gain (xavier.py:432) |

## 代码示例

```lua
-- Example: paddle.nn.initializer.XavierUniform
local paddle = require "paddle"
local nn = paddle.nn
local init = nn.initializer

local layer = nn.Linear{ in_features = 8, out_features = 8,
                         weight_attr = init.XavierUniform{} }
-- limit = gain * sqrt(6 / (fan_in + fan_out)) = sqrt(6/16)
local bound = math.sqrt(6.0 / 16.0)
local inside = true
for i = 1, 64 do
  if math.abs(layer.weight:item(i)) > bound then inside = false end
end
print("weight inside Xavier bound:", inside)
```

