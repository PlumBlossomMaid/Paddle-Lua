# paddle.jit.load

> 由 `tools/gen/gen_api_docs.lua` 从 `lua/paddle/jit/init.lua` 的 argrule schema 自动生成。**不要手改** —— 改 API 请改源码再重跑生成器。

`paddle.jit.load( path, [skip_load_weights] )`

**参数**

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|
| `path` | `string` | ✓ | `` | exported model directory |
| `skip_load_weights` | `BoolLike` |  | `false` | rejected by this build (jit::Load always reads weights) |

