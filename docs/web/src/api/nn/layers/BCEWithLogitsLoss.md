# paddle.nn.BCEWithLogitsLoss

> 由 `tools/gen/gen_api_docs.lua` 从 `lua/paddle/nn/layers/loss.lua` 的 argrule schema 自动生成。**不要手改** —— 改 API 请改源码再重跑生成器。

`paddle.nn.BCEWithLogitsLoss{ [weight], [reduction], [pos_weight], [name] }`

**参数**

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|
| `weight` | `any` |  | `` | per-element rescale tensor (loss.py:86); nil = none |
| `reduction` | `string` |  | `"mean"` | 'none' \| 'mean' \| 'sum' (loss.py:87) |
| `pos_weight` | `any` |  | `` | positive-class weight (loss.py:88); nil = none |
| `name` | `Optional { string }` |  | `` |  |

