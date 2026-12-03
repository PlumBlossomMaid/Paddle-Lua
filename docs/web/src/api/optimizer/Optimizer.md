# paddle.optimizer.Optimizer

> 由 `tools/gen/gen_api_docs.lua` 从 `lua/paddle/optimizer.lua` 的 argrule schema 自动生成。**不要手改** —— 改 API 请改源码再重跑生成器。

`paddle.optimizer.Optimizer{ parameters, [learning_rate], [weight_decay], [grad_clip] }`

**参数**

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|
| `parameters` | `ParamList` | ✓ | `` | net:parameters() -- pl.List of Tensor |
| `learning_rate` | `number` |  | `0.1` | learning rate (scheduler objects land with later batches) |
| `weight_decay` | `number` |  | `` | L2 coefficient (coupled: added into grad, see _grad_with_wd) |
| `grad_clip` | `any` |  | `` | gradient clipping -- NOT implemented in M1, keep nil |

## get_parameters

`paddle.optimizer.Optimizer:get_parameters( opt )`

**参数**

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|
| `opt` | `Optimizer` | ✓ | `` |  |

## step

`paddle.optimizer.Optimizer:step( opt, [set_gradients] )`

**参数**

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|
| `opt` | `Optimizer` | ✓ | `` |  |
| `set_gradients` | `any` |  | `` | kept for signature parity; not used in M1 |

## clear_grad

`paddle.optimizer.Optimizer:clear_grad( opt, [set_to_zero] )`

**参数**

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|
| `opt` | `Optimizer` | ✓ | `` |  |
| `set_to_zero` | `boolean` |  | `true` | zero grads (true, default); release form (false) not in M1 |

## 代码示例

```lua
-- Example: paddle.optimizer.Optimizer (base class)
-- Optimizer is the base class of all optimizers (SGD/Adam/Momentum inherit it);
-- in practice construct a subclass directly. This shows the public methods on the base class:
local paddle = require "paddle"
local nn = paddle.nn

local net = nn.Linear{ in_features = 2, out_features = 1 }
local opt = paddle.optimizer.SGD{ parameters = net:parameters(), learning_rate = 0.1 }

-- step / clear_grad have the same semantics on every optimizer (base-class contract)
local x = paddle.ones{ 1, 2 }
net(x):backward()
opt:step()
opt:clear_grad()
print("base-class contract: step + clear_grad")
```

