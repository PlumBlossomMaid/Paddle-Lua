# paddle.nn.functional.thresholded_relu

> 由 `tools/gen/gen_api_docs.lua` 从 `lua/paddle/nn/functional.lua` 的 argrule schema 自动生成。**不要手改** —— 改 API 请改源码再重跑生成器。

`paddle.nn.functional.thresholded_relu( x, [threshold], [value] )`

**参数**

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|
| `x` | `Tensor` | ✓ | `` | input tensor |
| `threshold` | `number` |  | `1.0` | activation threshold (activation.py:1654) |
| `value` | `number` |  | `0.0` | output value below threshold (activation.py:1655) |

