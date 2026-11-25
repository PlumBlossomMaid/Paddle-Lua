# paddle.nn.functional.cross_entropy

> 由 `tools/gen/gen_api_docs.lua` 从 `lua/paddle/nn/functional.lua` 的 argrule schema 自动生成。**不要手改** —— 改 API 请改源码再重跑生成器。

`paddle.nn.functional.cross_entropy( input, label, [weight], [ignore_index], [reduction], [soft_label], [axis], [use_softmax], [label_smoothing] )`

**参数**

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|
| `input` | `Tensor` | ✓ | `` | logits [N..., C] (fp32/64) |
| `label` | `Tensor` | ✓ | `` | class ids, 1-based (C4) |
| `weight` | `Tensor` |  | `` | class weights (v2, tasks 剩余) |
| `ignore_index` | `number` |  | `-100` | class id to ignore, 1-based (C4, nn.md sec.3) |
| `reduction` | `string` |  | `"mean"` | 'none' \| 'mean' \| 'sum' (loss.py:2965) |
| `soft_label` | `boolean` |  | `false` | one-hot target (v2, tasks 剩余) |
| `axis` | `number` |  | `-1` | class axis, 1-based (C4) |
| `use_softmax` | `boolean` |  | `true` | softmax inside op (loss.py:2910) |
| `label_smoothing` | `number` |  | `0.0` | smoothing epsilon (v2, tasks 剩余) |

