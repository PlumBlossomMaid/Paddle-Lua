# paddle.nn.Flatten

> 由 `tools/gen/gen_api_docs.lua` 从 `lua/paddle/nn/layers/common.lua` 的 argrule schema 自动生成。**不要手改** —— 改 API 请改源码再重跑生成器。

`paddle.nn.Flatten{ [start_axis], [stop_axis] }`

**参数**

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|
| `start_axis` | `number` |  | `2` | first dim to flatten, 1-based (C4; default 2 ≡ Python 1) |
| `stop_axis` | `number` |  | `-1` | last dim to flatten, 1-based (C4; default -1 = last) |

## 代码示例

```lua
-- Example: paddle.nn.Flatten
local paddle = require "paddle"
local nn = paddle.nn

local layer = nn.Flatten{}             -- flatten to 2-D by default
local x = paddle.ones{ 2, 3, 4 }
print(layer(x):shape())                 -- paddle.Size([2, 12])
```

