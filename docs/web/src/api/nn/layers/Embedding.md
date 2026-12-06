# paddle.nn.Embedding

> 由 `tools/gen/gen_api_docs.lua` 从 `lua/paddle/nn/layers/common.lua` 的 argrule schema 自动生成。**不要手改** —— 改 API 请改源码再重跑生成器。

`paddle.nn.Embedding{ num_embeddings, embedding_dim, [padding_idx], [sparse], [weight_attr], [name] }`

**参数**

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|
| `num_embeddings` | `number` | ✓ | `` | vocab size (common.py:2292) |
| `embedding_dim` | `number` | ✓ | `` | embedding vector size (common.py:2293) |
| `padding_idx` | `number` |  | `` | padding token id, 1-based (C4); nil = none |
| `sparse` | `boolean` |  | `false` | sparse gradient update (common.py:2295) |
| `weight_attr` | `any` |  | `` | initializer (v2, same as Linear) |
| `name` | `Optional { string }` |  | `` | optional layer name |

## 代码示例

```lua
-- Example: paddle.nn.Embedding
local paddle = require "paddle"
local nn = paddle.nn

local emb = nn.Embedding{ num_embeddings = 10, embedding_dim = 4 }
-- input is an id tensor (1-based ids, C4)
local ids = paddle.full{ {2}, 1, "int64" }
local y = emb(ids)
print(y:shape())                         -- paddle.Size({2, 4})
```

