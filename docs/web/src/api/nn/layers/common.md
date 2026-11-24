# paddle.nn.common

> 由 `tools/gen/gen_api_docs.lua` 从 `lua/paddle/nn/layers/common.lua` 的 argrule schema 自动生成。**不要手改** —— 改 API 请改源码再重跑生成器。

## Flatten{ ... }

`Flatten( [start_axis], [stop_axis] )`

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|
| `start_axis` | `number` |  | `2` | first dim to flatten, 1-based (C4; default 2 ≡ Python 1) |
| `stop_axis` | `number` |  | `-1` | last dim to flatten, 1-based (C4; default -1 = last) |

## Dropout{ ... }

`Dropout( [p], [axis], [mode], [inplace], [name] )`

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|
| `p` | `number` |  | `0.5` | zero-out probability (common.py:821) |
| `axis` | `any` |  | `` | dropout_nd axes; nil = element-wise |
| `mode` | `string` |  | `"upscale_in_train"` | 'upscale_in_train' \| 'downscale_in_infer' (common.py:824) |
| `inplace` | `boolean` |  | `false` | in-place variant (functional 报错,生成器 M2) |
| `name` | `Optional { string }` |  | `` | optional layer name |

## Dropout2D{ ... }

`Dropout2D( [p], [data_format], [name] )`

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|
| `p` | `number` |  | `0.5` | zero-out probability (common.py:917) |
| `data_format` | `string` |  | `"NCHW"` | 'NCHW' \| 'NHWC' (common.py:918) |
| `name` | `Optional { string }` |  | `` | optional layer name |

## Dropout3D{ ... }

`Dropout3D( [p], [data_format], [name] )`

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|
| `p` | `number` |  | `0.5` | zero-out probability (common.py:1001) |
| `data_format` | `string` |  | `"NCDHW"` | 'NCDHW' \| 'NDHWC' (common.py:1002) |
| `name` | `Optional { string }` |  | `` | optional layer name |

## Embedding{ ... }

`Embedding( num_embeddings, embedding_dim, [padding_idx], [sparse], [weight_attr], [name] )`

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|
| `num_embeddings` | `number` | ✓ | `` | vocab size (common.py:2292) |
| `embedding_dim` | `number` | ✓ | `` | embedding vector size (common.py:2293) |
| `padding_idx` | `number` |  | `` | padding token id, 1-based (C4); nil = none |
| `sparse` | `boolean` |  | `false` | sparse gradient update (common.py:2295) |
| `weight_attr` | `any` |  | `` | initializer (v2, 同 Linear) |
| `name` | `Optional { string }` |  | `` | optional layer name |

