# paddle.optimizer.Adam

> 由 `tools/gen/gen_api_docs.lua` 从 `lua/paddle/optimizer.lua` 的 argrule schema 自动生成。**不要手改** —— 改 API 请改源码再重跑生成器。

`paddle.optimizer.Adam{ parameters, [learning_rate], [beta1], [beta2], [epsilon], [weight_decay], [grad_clip] }`

**参数**

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|
| `parameters` | `ParamList` | ✓ | `` | net:parameters() -- pl.List of Tensor |
| `learning_rate` | `number` |  | `0.001` | learning rate (Python Adam default 0.001, adam.py:201) |
| `beta1` | `number` |  | `0.9` | first moment decay (adam.py:204) |
| `beta2` | `number` |  | `0.999` | second moment decay (adam.py:205) |
| `epsilon` | `number` |  | `1e-8` | denominator epsilon (adam.py:206) |
| `weight_decay` | `number` |  | `` | L2 coefficient (coupled) |
| `grad_clip` | `any` |  | `` | gradient clipping -- NOT implemented in M1, keep nil |

## 代码示例

```lua
-- Example: paddle.optimizer.Adam
local paddle = require "paddle"
local nn = paddle.nn

local net = nn.Linear{ in_features = 2, out_features = 1 }
local opt = paddle.optimizer.Adam{
  parameters = net:parameters(),
  learning_rate = 0.001,     -- beta1/beta2/epsilon match the Python defaults
}

local x = paddle.ones{ 1, 2 }
local y = net(x)
y:backward()
opt:step()
opt:clear_grad()
print("adam step done")
```

