# paddle.nn.initializer.Assign

> 由 `tools/gen/gen_api_docs.lua` 从 `lua/paddle/nn/initializer.lua` 的 argrule schema 自动生成。**不要手改** —— 改 API 请改源码再重跑生成器。

`paddle.nn.initializer.Assign( value )`

**参数**

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|
| `value` | `any` | ✓ | `` | number or Tensor (assign.py:274; Insight array pending) |

## 代码示例

```lua
-- Example: paddle.nn.initializer.Assign
local paddle = require "paddle"
local nn = paddle.nn
local init = nn.initializer

-- takes a number or a Tensor (both validated against the parameter shape)
local w = paddle.full{ { 2, 2 }, 7.0 }
local layer = nn.Linear{ in_features = 2, out_features = 2,
                         weight_attr = init.Assign{ value = w },
                         bias_attr = init.Assign{ value = 0.25 } }
print("weight[1]:", layer.weight:item(1))
print("bias[1]  :", layer.bias:item(1))
```

