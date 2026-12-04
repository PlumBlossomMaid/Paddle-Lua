# paddle.nn.Layer

> 由 `tools/gen/gen_api_docs.lua` 从 `lua/paddle/nn/layer.lua` 的 argrule schema 自动生成。**不要手改** —— 改 API 请改源码再重跑生成器。

## train

`paddle.nn.Layer:train( [mode] )`

**参数**

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|
| `mode` | `BoolLike` |  | `true` | true = training behavior (dropout etc.) |

## eval

`paddle.nn.Layer:eval(  )`

**参数**

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|

## apply

`paddle.nn.Layer:apply( fn )`

**参数**

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|
| `fn` | `func` | ✓ | `` | called on self and every sublayer (layers.py:872) |

## full_name

`paddle.nn.Layer:full_name(  )`

**参数**

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|

## named_parameters

`paddle.nn.Layer:named_parameters( [prefix], [remove_duplicate] )`

**参数**

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|
| `prefix` | `string` |  | `""` | prepended to every yielded name |
| `remove_duplicate` | `BoolLike` |  | `true` | yield a shared sublayer only once |

## named_buffers

`paddle.nn.Layer:named_buffers( [prefix], [remove_duplicate] )`

**参数**

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|
| `prefix` | `string` |  | `""` | prepended to every yielded name |
| `remove_duplicate` | `BoolLike` |  | `true` | yield a shared sublayer only once |

## named_sublayers

`paddle.nn.Layer:named_sublayers( [prefix], [remove_duplicate] )`

**参数**

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|
| `prefix` | `string` |  | `""` | prepended to every yielded name |
| `remove_duplicate` | `BoolLike` |  | `true` | yield a shared sublayer only once |

## parameters

`paddle.nn.Layer:parameters(  )`

**参数**

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|

## buffers

`paddle.nn.Layer:buffers(  )`

**参数**

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|

## sublayers

`paddle.nn.Layer:sublayers(  )`

**参数**

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|

## state_dict

`paddle.nn.Layer:state_dict(  )`

**参数**

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|

## set_state_dict

`paddle.nn.Layer:set_state_dict( layer, dict )`

**参数**

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|
| `layer` | `Layer` | ✓ | `` | the layer itself |
| `dict` | `table` | ✓ | `` | a state_dict() (or Python .pdparams) mapping |

## to

`paddle.nn.Layer:to( place )`

**参数**

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|
| `place` | `Union { string, device_mod.is_place }` | ✓ | `` | device string ('gpu:0') or a Place value |

## cpu

`paddle.nn.Layer:cpu(  )`

**参数**

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|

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
-- Example: paddle.nn.Layer (base class)
-- Layer is the base class of all layers, usually not instantiated directly; custom layers
-- subclass it and implement forward. Inheritance uses Penlight: local class = require "pl.class"; class(Base)
-- (plan/foundations.md sec.1, C11/D25: the class system is pl.class; there is no :extend())
local class = require "pl.class"
local paddle = require "paddle"
local nn = paddle.nn

local Double = class(nn.Layer)             -- Penlight inheritance
function Double:_init()
  self:super()                             -- base-class construction (seeds training etc.)
end
function Double:forward(x)
  return paddle.multiply(x, x)
end

local layer = Double{}
local x = paddle.full{ {2, 2}, 3.0 }
print(layer(x):item(1))                   -- 9.0
```

