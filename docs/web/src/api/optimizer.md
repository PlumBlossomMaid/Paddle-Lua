# paddle.optimizer

> 由 `tools/gen/gen_api_docs.lua` 从 `lua/paddle/optimizer.lua` 的 argrule schema 自动生成。**不要手改** —— 改 API 请改源码再重跑生成器。

## Optimizer{ ... }

`Optimizer( parameters, [learning_rate], [weight_decay], [grad_clip] )`

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|
| `parameters` | `ParamList` | ✓ | `` | net:parameters() -- pl.List of Tensor |
| `learning_rate` | `number` |  | `0.1` | learning rate (scheduler objects land with later batches) |
| `weight_decay` | `number` |  | `` | L2 coefficient (coupled: added into grad, see _grad_with_wd) |
| `grad_clip` | `any` |  | `` | gradient clipping -- NOT implemented in M1, keep nil |

## Optimizer:get_parameters

`Optimizer:get_parameters( opt )`

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|
| `opt` | `Optimizer` | ✓ | `` |  |

## Optimizer:step

`Optimizer:step( opt, [set_gradients] )`

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|
| `opt` | `Optimizer` | ✓ | `` |  |
| `set_gradients` | `any` |  | `` | kept for signature parity; not used in M1 |

## Optimizer:clear_grad

`Optimizer:clear_grad( opt, [set_to_zero] )`

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|
| `opt` | `Optimizer` | ✓ | `` |  |
| `set_to_zero` | `boolean` |  | `true` | zero grads (true, default); release form (false) not in M1 |

## SGD{ ... }

`SGD( parameters, [learning_rate], [weight_decay], [grad_clip] )`

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|
| `parameters` | `ParamList` | ✓ | `` | net:parameters() -- pl.List of Tensor |
| `learning_rate` | `number` |  | `0.001` | learning rate (Python SGD default 0.001, sgd.py:96) |
| `weight_decay` | `number` |  | `` | L2 coefficient (coupled) |
| `grad_clip` | `any` |  | `` | gradient clipping -- NOT implemented in M1, keep nil |

## Adam{ ... }

`Adam( parameters, [learning_rate], [beta1], [beta2], [epsilon], [weight_decay], [grad_clip] )`

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|
| `parameters` | `ParamList` | ✓ | `` | net:parameters() -- pl.List of Tensor |
| `learning_rate` | `number` |  | `0.001` | learning rate (Python Adam default 0.001, adam.py:201) |
| `beta1` | `number` |  | `0.9` | first moment decay (adam.py:204) |
| `beta2` | `number` |  | `0.999` | second moment decay (adam.py:205) |
| `epsilon` | `number` |  | `1e-8` | denominator epsilon (adam.py:206) |
| `weight_decay` | `number` |  | `` | L2 coefficient (coupled) |
| `grad_clip` | `any` |  | `` | gradient clipping -- NOT implemented in M1, keep nil |

## Momentum{ ... }

`Momentum( parameters, [learning_rate], [momentum], [weight_decay], [use_nesterov], [grad_clip] )`

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|
| `parameters` | `ParamList` | ✓ | `` | net:parameters() -- pl.List of Tensor |
| `learning_rate` | `number` |  | `0.001` | learning rate (Python Momentum default 0.001, momentum.py:151) |
| `momentum` | `number` |  | `0.9` | momentum factor (momentum.py:152) |
| `weight_decay` | `number` |  | `` | L2 coefficient (coupled) |
| `use_nesterov` | `boolean` |  | `false` | nesterov momentum (momentum.py:154) |
| `grad_clip` | `any` |  | `` | gradient clipping -- NOT implemented in M1, keep nil |

