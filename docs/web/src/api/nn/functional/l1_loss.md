# paddle.nn.functional.l1_loss

> 由 `tools/gen/gen_api_docs.lua` 从 `lua/paddle/nn/functional.lua` 的 argrule schema 自动生成。**不要手改** —— 改 API 请改源码再重跑生成器。

`paddle.nn.functional.l1_loss( input, label, [reduction] )`

**参数**

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|
| `input` | `Tensor` | ✓ | `` | prediction (float32/64/int) |
| `label` | `Tensor` | ✓ | `` | target, same shape |
| `reduction` | `string` |  | `"mean"` | 'none' \| 'mean' \| 'sum' (loss.py:1508) |

