# paddle.nn.AvgPool2D

> 由 `tools/gen/gen_api_docs.lua` 从 `lua/paddle/nn/layers/pooling.lua` 的 argrule schema 自动生成。**不要手改** —— 改 API 请改源码再重跑生成器。

`paddle.nn.AvgPool2D{ kernel_size, [stride], [padding], [ceil_mode], [exclusive], [divisor_override], [data_format], [name] }`

**参数**

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|
| `kernel_size` | `PoolLen` | ✓ | `` | pool window (int or {H,W}) |
| `stride` | `PoolLen` |  | `` | stride; nil = kernel_size (pooling.py:232) |
| `padding` | `any` |  | `0` | int / list / 'SAME' / 'VALID' (pooling.py:233) |
| `ceil_mode` | `boolean` |  | `false` | ceil output shape (pooling.py:234) |
| `exclusive` | `boolean` |  | `true` | exclude padding in avg (pooling.py:235) |
| `divisor_override` | `number` |  | `` | override division factor (pooling.py:236) |
| `data_format` | `string` |  | `"NCHW"` | 'NCHW' or 'NHWC' (pooling.py:237) |
| `name` | `Optional { string }` |  | `` | optional layer name |

