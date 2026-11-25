# paddle.nn.functional.maxout

> 由 `tools/gen/gen_api_docs.lua` 从 `lua/paddle/nn/functional.lua` 的 argrule schema 自动生成。**不要手改** —— 改 API 请改源码再重跑生成器。

`paddle.nn.functional.maxout( x, groups, [axis] )`

**参数**

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|
| `x` | `Tensor` | ✓ | `` | input 4-D tensor [N,C,H,W] |
| `groups` | `number` | ✓ | `` | channel groups (required) |
| `axis` | `number` |  | `2` | channel axis, 1-based; Python default 1 (activation.py:905) |

