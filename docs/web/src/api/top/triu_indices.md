# paddle.triu_indices

> 由 `tools/gen/gen_api_docs.lua` 从 `lua/paddle/top_ops.lua` 的 argrule schema 自动生成。**不要手改** —— 改 API 请改源码再重跑生成器。

`paddle.triu_indices( row, [col], [offset], [dtype] )`

**参数**

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|
| `row` | `number` | ✓ | `` | matrix rows |
| `col` | `number` |  | `` | matrix cols; default = row |
| `offset` | `number` |  | `0` | diagonal offset |
| `dtype` | `dtype` |  | `` | index dtype (object or name), default int64 |

