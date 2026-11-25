# paddle.io.BatchSampler

> 由 `tools/gen/gen_api_docs.lua` 从 `lua/paddle/io.lua` 的 argrule schema 自动生成。**不要手改** —— 改 API 请改源码再重跑生成器。

`paddle.io.BatchSampler{ sampler, [batch_size], [drop_last] }`

**参数**

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|
| `sampler` | `Sampler` | ✓ | `` | indices sampler |
| `batch_size` | `number` |  | `1` | samples per batch |
| `drop_last` | `boolean` |  | `false` | drop the last incomplete batch |

