# paddle.nn.PReLU

> 由 `tools/gen/gen_api_docs.lua` 从 `lua/paddle/nn/layers/activation.lua` 的 argrule schema 自动生成。**不要手改** —— 改 API 请改源码再重跑生成器。

`paddle.nn.PReLU{ [num_parameters], [init], [weight_attr], [data_format], [name] }`

**参数**

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|
| `num_parameters` | `number` |  | `1` | 1 or num_channels (activation.py:579) |
| `init` | `number` |  | `0.25` | init value of weight (activation.py:580) |
| `weight_attr` | `any` |  | `` | initializer (v2, 同 Linear) |
| `data_format` | `string` |  | `"NCHW"` | NC/NCL/NCHW/NCDHW/NLC/NHWC/NDHWC (activation.py:581) |
| `name` | `Optional { string }` |  | `` |  |

