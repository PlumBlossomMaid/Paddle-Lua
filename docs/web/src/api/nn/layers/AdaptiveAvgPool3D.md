# paddle.nn.AdaptiveAvgPool3D

> 由 `tools/gen/gen_api_docs.lua` 从 `lua/paddle/nn/layers/pooling.lua` 的 argrule schema 自动生成。**不要手改** —— 改 API 请改源码再重跑生成器。

`paddle.nn.AdaptiveAvgPool3D{ output_size, [data_format], [name] }`

**参数**

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|
| `output_size` | `PoolLen` | ✓ | `` | target {D,H,W} (int = all) |
| `data_format` | `string` |  | `"NCDHW"` | 'NCDHW' or 'NDHWC' (pooling.py:1222) |
| `name` | `Optional { string }` |  | `` | optional layer name |

