# paddle.uniform

> 由 `tools/gen/gen_api_docs.lua` 从 `lua/paddle/top_ops.lua` 的 argrule schema 自动生成。**不要手改** —— 改 API 请改源码再重跑生成器。

`paddle.uniform( shape, [dtype], [min], [max], [seed] )`

**参数**

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|
| `shape` | `list<number>` | ✓ | `` | output shape |
| `dtype` | `dtype` |  | `` | dtype (object or name) |
| `min` | `number` |  | `0.0` | lower bound (inclusive) |
| `max` | `number` |  | `1.0` | upper bound (exclusive) |
| `seed` | `number` |  | `0` | random seed |

