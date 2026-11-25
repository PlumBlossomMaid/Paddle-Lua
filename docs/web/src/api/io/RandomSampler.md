# paddle.io.RandomSampler

> 由 `tools/gen/gen_api_docs.lua` 从 `lua/paddle/io.lua` 的 argrule schema 自动生成。**不要手改** —— 改 API 请改源码再重跑生成器。

`paddle.io.RandomSampler{ dataset, [replacement], [num_samples], [seed] }`

**参数**

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|
| `dataset` | `Dataset` | ✓ | `` | dataset to sample |
| `replacement` | `boolean` |  | `false` | sample with replacement |
| `num_samples` | `number` |  | `` | samples to draw (default: len(dataset)) |
| `seed` | `number` |  | `` | reproducible seed (Insight/numpy-aligned) |

## 代码示例

```lua
-- Example: paddle.io.RandomSampler
local paddle = require "paddle"
local io = paddle.io

local x = paddle.ones{ 4, 2 }
local ds = io.TensorDataset{ tensors = { x } }
local smp = io.RandomSampler{ dataset = ds, seed = 42 }
print(smp:len())                    -- 4
```

