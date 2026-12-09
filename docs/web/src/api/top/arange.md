# paddle.arange

> 由 `tools/gen/gen_api_docs.lua` 从 `lua/paddle/top_ops.lua` 的 argrule schema 自动生成。**不要手改** —— 改 API 请改源码再重跑生成器。

`paddle.arange( start, [end], [step], [dtype] )`

**参数**

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|
| `start` | `number` | ✓ | `` | start (used as end when end is omitted) |
| `end` | `number` |  | `` | end (exclusive); omit for [0, start) |
| `step` | `number` |  | `1` | step |
| `dtype` | `dtype` |  | `` | dtype (object or name); int64 for all-integer bounds |

