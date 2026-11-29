# paddle.nn.initializer.Normal

> 由 `tools/gen/gen_api_docs.lua` 从 `lua/paddle/nn/initializer.lua` 的 argrule schema 自动生成。**不要手改** —— 改 API 请改源码再重跑生成器。

`paddle.nn.initializer.Normal( [mean], [std] )`

**参数**

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|
| `mean` | `number` |  | `0.0` | gaussian mean (normal.py:288) |
| `std` | `number` |  | `1.0` | gaussian std (normal.py:289) |

## 代码示例

```lua
-- Example: paddle.nn.initializer.Normal
local paddle = require "paddle"
local nn = paddle.nn
local init = nn.initializer

local layer = nn.Linear{ in_features = 4, out_features = 4,
                         weight_attr = init.Normal{ mean = 0.0, std = 0.01 } }
print("weight:", layer.weight:shape())
```

