# paddle.randint

> 由 `tools/gen/gen_api_docs.lua` 从 `lua/paddle/top_ops.lua` 的 argrule schema 自动生成。**不要手改** —— 改 API 请改源码再重跑生成器。

`paddle.randint( [low], high, [shape], [dtype] )`

**参数**

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|
| `low` | `number` |  | `0` | lower bound (inclusive) |
| `high` | `number` | ✓ | `` | upper bound (exclusive) |
| `shape` | `list<number>` |  | `` | output shape, default {1} |
| `dtype` | `dtype` |  | `` | dtype (object or name), default int64 |

