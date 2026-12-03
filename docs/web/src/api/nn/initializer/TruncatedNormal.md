# paddle.nn.initializer.TruncatedNormal

> 由 `tools/gen/gen_api_docs.lua` 从 `lua/paddle/nn/initializer.lua` 的 argrule schema 自动生成。**不要手改** —— 改 API 请改源码再重跑生成器。

`paddle.nn.initializer.TruncatedNormal( [mean], [std], [a], [b] )`

**参数**

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|
| `mean` | `number` |  | `0.0` | gaussian mean (normal.py:349) |
| `std` | `number` |  | `1.0` | gaussian std (normal.py:350) |
| `a` | `number` |  | `-2.0` | lower cutoff (normal.py:351) |
| `b` | `number` |  | `2.0` | upper cutoff (normal.py:352) |

## 代码示例

```lua
-- Example: paddle.nn.initializer.TruncatedNormal
local paddle = require "paddle"
local nn = paddle.nn
local init = nn.initializer

local w = paddle.zeros{ 4, 4 }
init.TruncatedNormal{ mean = 0.0, std = 0.5, a = -1.0, b = 1.0 }(w)
-- truncation keeps the value range
print("element inside [-1,1]:", math.abs(w:item(1)) <= 1.0)
```

