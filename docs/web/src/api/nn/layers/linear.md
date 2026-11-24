# paddle.nn.linear

> 由 `tools/gen/gen_api_docs.lua` 从 `lua/paddle/nn/layers/linear.lua` 的 argrule schema 自动生成。**不要手改** —— 改 API 请改源码再重跑生成器。

## Linear{ ... }

`Linear( in_features, out_features, [weight_attr], [bias_attr], [name] )`

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|
| `in_features` | `number` | ✓ | `` | number of input units |
| `out_features` | `number` | ✓ | `` | number of output units |
| `weight_attr` | `any` |  | `` | initializer for weight (2.9.3) |
| `bias_attr` | `any` |  | `` | false = no bias; initializer lands with 2.9.3 |
| `name` | `Optional { string }` |  | `` | optional layer name |

