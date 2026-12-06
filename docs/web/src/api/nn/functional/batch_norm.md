# paddle.nn.functional.batch_norm

> 由 `tools/gen/gen_api_docs.lua` 从 `lua/paddle/nn/functional.lua` 的 argrule schema 自动生成。**不要手改** —— 改 API 请改源码再重跑生成器。

`paddle.nn.functional.batch_norm( x, running_mean, running_var, [weight], [bias], [training], [momentum], [epsilon], [data_format], [use_global_stats] )`

**参数**

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|
| `x` | `Tensor` | ✓ | `` | input [N,C,...] (float32/64) |
| `running_mean` | `Tensor` | ✓ | `` | running mean (1-D, C) |
| `running_var` | `Tensor` | ✓ | `` | running variance (1-D, C) |
| `weight` | `Tensor` |  | `` | scale gamma (1-D, C); nil = identity |
| `bias` | `Tensor` |  | `` | shift beta (1-D, C); nil = zero |
| `training` | `boolean` |  | `false` | train mode; is_test = not training (norm.py:258) |
| `momentum` | `number` |  | `0.9` | running stats momentum (norm.py:256) |
| `epsilon` | `number` |  | `1e-5` | variance epsilon (norm.py:257) |
| `data_format` | `string` |  | `"NCHW"` | 'NC'/'NCL'/'NCHW'/'NCDHW' -> NCHW; 'NLC'/'NHWC'/'NDHWC' -> NHWC |
| `use_global_stats` | `boolean` |  | `` | nil: is_test by training (norm.py:246) |

## 代码示例

```lua
-- Example: paddle.nn.functional.batch_norm
local paddle = require "paddle"
local F = paddle.nn.functional

local x = paddle.full{ {2, 3}, 1.0 }
local running_mean = paddle.zeros{ 3 }
local running_var = paddle.ones{ 3 }
local y = F.batch_norm{ x = x, running_mean = running_mean, running_var = running_var }
print(y:shape())                        -- paddle.Size({2, 3})
```

