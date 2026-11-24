# paddle.io

> 由 `tools/gen/gen_api_docs.lua` 从 `lua/paddle/io.lua` 的 argrule schema 自动生成。**不要手改** —— 改 API 请改源码再重跑生成器。

## TensorDataset{ ... }

`TensorDataset( tensors )`

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|
| `tensors` | `table` | ✓ | `` | list/pl.List of Tensors, same 1st-dim size |

## ConcatDataset{ ... }

`ConcatDataset( datasets )`

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|
| `datasets` | `table` | ✓ | `` | list/pl.List of Dataset (no IterableDataset) |

## Subset{ ... }

`Subset( dataset, indices )`

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|
| `dataset` | `Dataset` | ✓ | `` | the whole Dataset |
| `indices` | `table` | ✓ | `` | list/pl.List of 1-based indices into the whole set |

## SequenceSampler{ ... }

`SequenceSampler( data_source )`

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|
| `data_source` | `Dataset` | ✓ | `` | dataset to sample |

## RandomSampler{ ... }

`RandomSampler( dataset, [replacement], [num_samples], [seed] )`

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|
| `dataset` | `Dataset` | ✓ | `` | dataset to sample |
| `replacement` | `boolean` |  | `false` | sample with replacement |
| `num_samples` | `number` |  | `` | samples to draw (default: len(dataset)) |
| `seed` | `number` |  | `` | reproducible seed (Insight/numpy-aligned) |

## WeightedRandomSampler{ ... }

`WeightedRandomSampler( weights, num_samples, [replacement], [seed] )`

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|
| `weights` | `table` | ✓ | `` | list of non-negative weights (1-based per sample) |
| `num_samples` | `number` | ✓ | `` | number of samples to draw |
| `replacement` | `boolean` |  | `true` | sample with replacement |
| `seed` | `number` |  | `` | reproducible seed |

## BatchSampler{ ... }

`BatchSampler( sampler, [batch_size], [drop_last] )`

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|
| `sampler` | `Sampler` | ✓ | `` | indices sampler |
| `batch_size` | `number` |  | `1` | samples per batch |
| `drop_last` | `boolean` |  | `false` | drop the last incomplete batch |

## DataLoader{ ... }

`DataLoader( dataset, [batch_size], [shuffle], [drop_last], [num_workers], [config], [dataset_len], [collate_fn], [sampler], [batch_sampler], [prefetch], [seed] )`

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

