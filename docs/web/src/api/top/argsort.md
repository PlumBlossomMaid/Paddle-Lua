# paddle.argsort

> 由 `tools/gen/gen_api_docs.lua` 从 `lua/paddle/top_ops.lua` 的 argrule schema 自动生成。**不要手改** —— 改 API 请改源码再重跑生成器。

`paddle.argsort( x, [axis], [descending], [stable] )`

**参数**

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|
| `x` | `Tensor` | ✓ | `` | input tensor |
| `axis` | `any` |  | `` | 1-based axis (omit = last dim) |
| `descending` | `boolean` |  | `false` | sort descending |
| `stable` | `boolean` |  | `false` | stable sort |

