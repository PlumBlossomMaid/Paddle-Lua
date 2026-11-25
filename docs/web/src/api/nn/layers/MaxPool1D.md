# paddle.nn.MaxPool1D

> 由 `tools/gen/gen_api_docs.lua` 从 `lua/paddle/nn/layers/pooling.lua` 的 argrule schema 自动生成。**不要手改** —— 改 API 请改源码再重跑生成器。

`paddle.nn.MaxPool1D{ kernel_size, [stride], [padding], [return_mask], [ceil_mode], [dilation], [name] }`

**参数**

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|
| `kernel_size` | `PoolLen` | ✓ | `` | pool window (int or {L}) |
| `stride` | `PoolLen` |  | `` | stride; nil = kernel_size (pooling.py:685) |
| `padding` | `any` |  | `0` | int / list / 'SAME' / 'VALID' (pooling.py:686) |
| `return_mask` | `boolean` |  | `false` | also return max indices (pooling.py:687) |
| `ceil_mode` | `boolean` |  | `false` | ceil output shape (pooling.py:688) |
| `dilation` | `PoolLen` |  | `1` | dilation (pooling.py:689) |
| `name` | `Optional { string }` |  | `` | optional layer name |

