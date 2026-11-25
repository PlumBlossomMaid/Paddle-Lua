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

