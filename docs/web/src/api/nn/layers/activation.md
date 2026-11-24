# paddle.nn.activation

> 由 `tools/gen/gen_api_docs.lua` 从 `lua/paddle/nn/layers/activation.lua` 的 argrule schema 自动生成。**不要手改** —— 改 API 请改源码再重跑生成器。

## Softmax{ ... }

`Softmax( [axis], [name] )`

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|
| `axis` | `number` |  | `-1` | softmax axis, 1-based (activation.py:1628) |
| `name` | `Optional { string }` |  | `` |  |

## LogSoftmax{ ... }

`LogSoftmax( [axis], [name] )`

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|
| `axis` | `number` |  | `-1` | log-softmax axis, 1-based (activation.py:1690) |
| `name` | `Optional { string }` |  | `` |  |

## PReLU{ ... }

`PReLU( [num_parameters], [init], [weight_attr], [data_format], [name] )`

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|
| `num_parameters` | `number` |  | `1` | 1 or num_channels (activation.py:579) |
| `init` | `number` |  | `0.25` | init value of weight (activation.py:580) |
| `weight_attr` | `any` |  | `` | initializer (v2, 同 Linear) |
| `data_format` | `string` |  | `"NCHW"` | NC/NCL/NCHW/NCDHW/NLC/NHWC/NDHWC (activation.py:581) |
| `name` | `Optional { string }` |  | `` |  |

## CELU{ ... }

`CELU(  )`

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|

## ELU{ ... }

`ELU(  )`

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|

## GELU{ ... }

`GELU(  )`

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|

## Hardshrink{ ... }

`Hardshrink(  )`

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|

## Hardswish{ ... }

`Hardswish(  )`

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|

## Tanh{ ... }

`Tanh(  )`

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|

## Hardtanh{ ... }

`Hardtanh(  )`

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|

## ReLU6{ ... }

`ReLU6(  )`

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|

## SELU{ ... }

`SELU(  )`

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|

## LeakyReLU{ ... }

`LeakyReLU(  )`

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|

## Sigmoid{ ... }

`Sigmoid(  )`

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|

## Hardsigmoid{ ... }

`Hardsigmoid(  )`

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|

## Softplus{ ... }

`Softplus(  )`

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|

## Softshrink{ ... }

`Softshrink(  )`

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|

## Softsign{ ... }

`Softsign(  )`

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|

## Swish{ ... }

`Swish(  )`

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|

## Mish{ ... }

`Mish(  )`

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|

## Tanhshrink{ ... }

`Tanhshrink(  )`

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|

## ThresholdedReLU{ ... }

`ThresholdedReLU(  )`

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|

## Silu{ ... }

`Silu(  )`

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|

## LogSigmoid{ ... }

`LogSigmoid(  )`

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|

## ReLU{ ... }

`ReLU(  )`

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|

## Maxout{ ... }

`Maxout(  )`

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|

## Softmax2D{ ... }

`Softmax2D(  )`

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|

## RReLU{ ... }

`RReLU(  )`

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|

