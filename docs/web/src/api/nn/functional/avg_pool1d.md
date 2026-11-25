# paddle.nn.functional.avg_pool1d

> 由 `tools/gen/gen_api_docs.lua` 从 `lua/paddle/nn/functional.lua` 的 argrule schema 自动生成。**不要手改** —— 改 API 请改源码再重跑生成器。

`paddle.nn.functional.avg_pool1d( x, kernel_size, [stride], [padding], [exclusive], [ceil_mode] )`

**参数**

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|
| `x` | `Tensor` | ✓ | `` | 3-D [N,C,L] tensor (NCL) |
| `kernel_size` | `PoolLen` | ✓ | `` | pool window (int or {L}) |
| `stride` | `PoolLen` |  | `` | stride (default kernel_size) |
| `padding` | `PoolPad` |  | `0` | 'SAME'/'VALID' / int / {L} / 2-list / pair-list |
| `exclusive` | `boolean` |  | `true` | exclude padding in avg (pooling.py:258) |
| `ceil_mode` | `boolean` |  | `false` | ceil output shape (pooling.py:259) |

