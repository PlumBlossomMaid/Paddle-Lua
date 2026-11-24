# paddle.nn.norm

> 由 `tools/gen/gen_api_docs.lua` 从 `lua/paddle/nn/layers/norm.lua` 的 argrule schema 自动生成。**不要手改** —— 改 API 请改源码再重跑生成器。

## LayerNorm{ ... }

`LayerNorm( normalized_shape, [epsilon], [elementwise_affine], [bias], [weight_attr], [bias_attr], [name] )`

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|
| `normalized_shape` | `Union { number,
    table }` | ✓ | `` | 归一化形状:int 或 {n1,n2,...}(最后 n 维) |
| `epsilon` | `number` |  | `1e-5` | variance epsilon (norm.py:598) |
| `elementwise_affine` | `boolean` |  | `true` | False → 不创建 weight/bias |
| `bias` | `boolean` |  | `true` | False → 不创建 bias(仍可创建 weight) |
| `weight_attr` | `any` |  | `` | false = no weight; default Constant(1.0) |
| `bias_attr` | `any` |  | `` | false = no bias; default Constant(0.0) |
| `name` | `Optional { string }` |  | `` |  |

## GroupNorm{ ... }

`GroupNorm( num_groups, num_channels, [epsilon], [affine], [weight_attr], [bias_attr], [data_format], [name] )`

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|
| `num_groups` | `number` | ✓ | `` | number of groups (norm.py:426) |
| `num_channels` | `number` | ✓ | `` | channel count C (norm.py:426) |
| `epsilon` | `number` |  | `1e-5` | variance epsilon (norm.py:426) |
| `affine` | `boolean` |  | `true` | False → 不创建 weight/bias |
| `weight_attr` | `any` |  | `` | false = no scale; default Constant(1.0) |
| `bias_attr` | `any` |  | `` | false = no shift; default Constant(0.0) |
| `data_format` | `string` |  | `"NCHW"` | 'NCL'/'NCHW'/'NCDHW'/'NLC'/'NHWC'/'NDHWC' |
| `name` | `Optional { string }` |  | `` |  |

