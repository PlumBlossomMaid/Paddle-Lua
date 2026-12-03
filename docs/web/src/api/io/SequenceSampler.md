# paddle.io.SequenceSampler

> 由 `tools/gen/gen_api_docs.lua` 从 `lua/paddle/io.lua` 的 argrule schema 自动生成。**不要手改** —— 改 API 请改源码再重跑生成器。

`paddle.io.SequenceSampler{ data_source }`

**参数**

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|
| `data_source` | `Dataset` | ✓ | `` | dataset to sample |

## 代码示例

```lua
-- Example: paddle.io.SequenceSampler
local paddle = require "paddle"
local io = paddle.io

local x = paddle.ones{ 4, 2 }
local ds = io.TensorDataset{ tensors = { x } }
local smp = io.SequenceSampler{ data_source = ds }
print(smp:len())                    -- 4 (sequential sampling 1..4)
```

