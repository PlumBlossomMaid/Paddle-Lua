# paddle.nn.initializer.Constant

> 由 `tools/gen/gen_api_docs.lua` 从 `lua/paddle/nn/initializer.lua` 的 argrule schema 自动生成。**不要手改** —— 改 API 请改源码再重跑生成器。

`paddle.nn.initializer.Constant( [value] )`

**参数**

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|
| `value` | `number` |  | `0.0` | fill value (constant.py:141) |

## 代码示例

```lua
-- Example: paddle.nn.initializer.Constant
local paddle = require "paddle"
local nn = paddle.nn
local init = nn.initializer

local layer = nn.Linear{ in_features = 2, out_features = 3,
                         weight_attr = init.Constant{ value = 0.5 },
                         bias_attr = init.Constant{ value = 0.1 } }
print("weight[1]:", layer.weight:item(1))
print("bias[1]  :", layer.bias:item(1))
```

