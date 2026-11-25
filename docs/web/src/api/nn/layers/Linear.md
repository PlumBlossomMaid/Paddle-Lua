# paddle.nn.Linear

> 由 `tools/gen/gen_api_docs.lua` 从 `lua/paddle/nn/layers/linear.lua` 的 argrule schema 自动生成。**不要手改** —— 改 API 请改源码再重跑生成器。

`paddle.nn.Linear{ in_features, out_features, [weight_attr], [bias_attr], [name] }`

**参数**

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|
| `in_features` | `number` | ✓ | `` | number of input units |
| `out_features` | `number` | ✓ | `` | number of output units |
| `weight_attr` | `any` |  | `` | initializer for weight (2.9.3) |
| `bias_attr` | `any` |  | `` | false = no bias; initializer lands with 2.9.3 |
| `name` | `Optional { string }` |  | `` | optional layer name |

## 代码示例

```lua
-- Example: paddle.nn.Linear
local paddle = require "paddle"
local nn = paddle.nn

local layer = nn.Linear{ in_features = 4, out_features = 3 }

-- 表内位置形态等价:nn.Linear{4, 3}
local x = paddle.ones{ 2, 4 }     -- [batch, in_features]
local y = layer(x)                -- 层实例可直接调用(等价 layer:forward(x))
print(y:shape())                  -- {2, 3}

-- 权重在构造时注册为可学习参数
for _, p in layer:named_parameters() do
  print(p)                        -- weight / bias(参数名,形状见 state_dict)
end
```

