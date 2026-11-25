# paddle.optimizer.Momentum

> 由 `tools/gen/gen_api_docs.lua` 从 `lua/paddle/optimizer.lua` 的 argrule schema 自动生成。**不要手改** —— 改 API 请改源码再重跑生成器。

`paddle.optimizer.Momentum{ parameters, [learning_rate], [momentum], [weight_decay], [use_nesterov], [grad_clip] }`

**参数**

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|
| `parameters` | `ParamList` | ✓ | `` | net:parameters() -- pl.List of Tensor |
| `learning_rate` | `number` |  | `0.001` | learning rate (Python Momentum default 0.001, momentum.py:151) |
| `momentum` | `number` |  | `0.9` | momentum factor (momentum.py:152) |
| `weight_decay` | `number` |  | `` | L2 coefficient (coupled) |
| `use_nesterov` | `boolean` |  | `false` | nesterov momentum (momentum.py:154) |
| `grad_clip` | `any` |  | `` | gradient clipping -- NOT implemented in M1, keep nil |

## 代码示例

```lua
-- Example: paddle.optimizer.Momentum
local paddle = require "paddle"
local nn = paddle.nn

local net = nn.Linear{ in_features = 2, out_features = 1 }
local opt = paddle.optimizer.Momentum{
  parameters = net:parameters(),
  learning_rate = 0.01,
  momentum = 0.9,
}

local x = paddle.ones{ 1, 2 }
local y = net(x)
y:backward()
opt:step()
opt:clear_grad()
print("momentum step done")
```

