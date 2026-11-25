# paddle.io.WeightedRandomSampler

> 由 `tools/gen/gen_api_docs.lua` 从 `lua/paddle/io.lua` 的 argrule schema 自动生成。**不要手改** —— 改 API 请改源码再重跑生成器。

`paddle.io.WeightedRandomSampler{ weights, num_samples, [replacement], [seed] }`

**参数**

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|
| `weights` | `table` | ✓ | `` | list of non-negative weights (1-based per sample) |
| `num_samples` | `number` | ✓ | `` | number of samples to draw |
| `replacement` | `boolean` |  | `true` | sample with replacement |
| `seed` | `number` |  | `` | reproducible seed |

## 代码示例

```lua
-- Example: paddle.io.WeightedRandomSampler
local paddle = require "paddle"
local io = paddle.io

local x = paddle.ones{ 4, 2 }
local ds = io.TensorDataset{ tensors = { x } }
local smp = io.WeightedRandomSampler{ weights = { 1, 1, 1, 1 },
                                      num_samples = 4, seed = 42 }
print(smp:len())                         -- 4
```

