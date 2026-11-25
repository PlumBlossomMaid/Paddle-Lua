# paddle.nn.Layer

> 由 `tools/gen/gen_api_docs.lua` 从 `lua/paddle/nn/layer.lua` 的 argrule schema 自动生成。**不要手改** —— 改 API 请改源码再重跑生成器。

## add_parameter

`paddle.nn.Layer:add_parameter( name, tensor )`

**参数**

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|
| `name` | `string` | ✓ | `` |  |
| `tensor` | `TensorContract` | ✓ | `` |  |

## add_sublayer

`paddle.nn.Layer:add_sublayer( name, sublayer )`

**参数**

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|
| `name` | `string` | ✓ | `` |  |
| `sublayer` | `LayerContract` | ✓ | `` |  |

## create_parameter

`paddle.nn.Layer:create_parameter( shape, [dtype], [default_initializer] )`

**参数**

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|
| `shape` | `IntList` | ✓ | `` |  |
| `dtype` | `any` |  | `` |  |
| `default_initializer` | `Callable` |  | `` |  |

## 代码示例

```lua
-- Example: paddle.nn.Layer(基类)
-- Layer 是所有层的基类,通常不直接实例化;自定义层继承它并实现 forward
local paddle = require "paddle"
local nn = paddle.nn

local Double = nn.Layer:extend()
function Double:_init() end
function Double:forward(x)
  return x * x                            -- 两侧须为 Tensor
end

local layer = Double{}
local x = paddle.full{ {2, 2}, 3.0 }
print(layer(x):item(1))                   -- 9.0
```

