# paddle.CrossEntropyLoss

> 由 `tools/gen/gen_api_docs.lua` 从 `lua/paddle/nn/layers/loss.lua` 的 argrule schema 自动生成。**不要手改** —— 改 API 请改源码再重跑生成器。

`paddle.CrossEntropyLoss{ [weight], [ignore_index], [reduction], [soft_label], [axis], [use_softmax], [label_smoothing] }`

**参数**

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|
| `weight` | `any` |  | `` | class weights (v2, functional 报错) |
| `ignore_index` | `number` |  | `-100` | class id to ignore, 1-based (C4, nn.md sec.3) |
| `reduction` | `string` |  | `"mean"` | 'none' \| 'mean' \| 'sum' (loss.py:498) |
| `soft_label` | `boolean` |  | `false` | one-hot target (v2, functional 报错) |
| `axis` | `number` |  | `-1` | class axis, 1-based (C4) |
| `use_softmax` | `boolean` |  | `true` | softmax inside (loss.py:501) |
| `label_smoothing` | `number` |  | `0.0` | smoothing epsilon (v2, functional 报错) |

