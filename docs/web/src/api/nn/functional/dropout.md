# paddle.nn.functional.dropout

> 由 `tools/gen/gen_api_docs.lua` 从 `lua/paddle/nn/functional.lua` 的 argrule schema 自动生成。**不要手改** —— 改 API 请改源码再重跑生成器。

`paddle.nn.functional.dropout( x, [p], [axis], [training], [inplace], [mode] )`

**参数**

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|
| `x` | `Tensor` | ✓ | `` | input (fp16/fp32/fp64) |
| `p` | `number` |  | `0.5` | zero-out probability (common.py:1235) |
| `axis` | `any` |  | `` | dropout_nd axes; nil = element-wise (v2) |
| `training` | `boolean` |  | `true` | train phase; is_test = not training (common.py:1427) |
| `inplace` | `boolean` |  | `false` | in-place variant (generator M2) |
| `mode` | `string` |  | `"upscale_in_train"` | 'upscale_in_train' \| 'downscale_in_infer' (common.py:1238) |

