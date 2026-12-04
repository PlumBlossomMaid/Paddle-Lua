# paddle.io.DataLoader

> 由 `tools/gen/gen_api_docs.lua` 从 `lua/paddle/io.lua` 的 argrule schema 自动生成。**不要手改** —— 改 API 请改源码再重跑生成器。

`paddle.io.DataLoader{ dataset, [batch_size], [shuffle], [drop_last], [num_workers], [config], [dataset_len], [collate_fn], [sampler], [batch_sampler], [prefetch], [seed] }`

**参数**

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|
| `dataset` | `Union{ Dataset, func }` | ✓ | `` | Dataset instance (num_workers=0) or pure factory fn (P13) |
| `batch_size` | `number` |  | `1` | samples per batch |
| `shuffle` | `boolean` |  | `false` | shuffle each epoch (RNG = Insight choice) |
| `drop_last` | `boolean` |  | `false` | drop the last incomplete batch |
| `num_workers` | `number` |  | `0` | 0 = single worker; >0 = Lanes worker pool (P13) |
| `config` | `table` |  | `` | pure-data config passed to the dataset factory (multi-worker) |
| `dataset_len` | `number` |  | `` | sample count for factory datasets (multi-worker; sampler needs it) |
| `collate_fn` | `func` |  | `` | default collate if nil |
| `sampler` | `Sampler` |  | `` | custom indices sampler (mutually exclusive with shuffle) |
| `batch_sampler` | `BatchSampler` |  | `` | custom batch sampler (overrides batch_size/shuffle/drop_last) |
| `prefetch` | `number` |  | `2` | reserved for P13 (Lanes) |
| `seed` | `number` |  | `` | reproducible shuffle seed (Insight/numpy aligned) |

## len

`paddle.io.DataLoader:len(  )`

**参数**

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|

## iter

`paddle.io.DataLoader:iter(  )`

**参数**

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|

## 代码示例

```lua
-- Example: paddle.io.DataLoader
local paddle = require "paddle"
local io = paddle.io

local x = paddle.ones{ 4, 2 }
local y = paddle.ones{ 4 }
local ds = io.TensorDataset{ tensors = { x, y } }
local dl = io.DataLoader{ dataset = ds, batch_size = 2, shuffle = false }

-- iter() returns (batch_no, batch)
local n = 0
for _, batch in dl:iter() do
  n = n + 1
end
print(n)                           -- 2 batches
```

