# paddle.optimizer.SGD

> 由 `tools/gen/gen_api_docs.lua` 从 `lua/paddle/optimizer.lua` 的 argrule schema 自动生成。**不要手改** —— 改 API 请改源码再重跑生成器。

`paddle.optimizer.SGD{ parameters, [learning_rate], [weight_decay], [grad_clip] }`

**参数**

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|
| `parameters` | `ParamList` | ✓ | `` | net:parameters() -- pl.List of Tensor |
| `learning_rate` | `number` |  | `0.001` | learning rate (Python SGD default 0.001, sgd.py:96) |
| `weight_decay` | `number` |  | `` | L2 coefficient (coupled) |
| `grad_clip` | `any` |  | `` | gradient clipping -- NOT implemented in M1, keep nil |

## 代码示例

```lua
-- Example: paddle.optimizer.SGD
local paddle = require "paddle"
local nn = paddle.nn

local net = nn.Linear{ in_features = 2, out_features = 1 }
local opt = paddle.optimizer.SGD{
  parameters = net:parameters(),   -- pl.List of Tensor (learnable params)
  learning_rate = 0.1,
}

-- one training step: forward -> backward -> step -> clear_grad
local x = paddle.ones{ 1, 2 }
local y = net(x)
y:backward()
opt:step()
opt:clear_grad()
print("sgd step done")
```

