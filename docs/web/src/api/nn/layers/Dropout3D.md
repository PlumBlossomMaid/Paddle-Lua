# paddle.nn.Dropout3D

> 由 `tools/gen/gen_api_docs.lua` 从 `lua/paddle/nn/layers/common.lua` 的 argrule schema 自动生成。**不要手改** —— 改 API 请改源码再重跑生成器。

`paddle.nn.Dropout3D{ [p], [data_format], [name] }`

**参数**

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|
| `p` | `number` |  | `0.5` | zero-out probability (common.py:1001) |
| `data_format` | `string` |  | `"NCDHW"` | 'NCDHW' \| 'NDHWC' (common.py:1002) |
| `name` | `Optional { string }` |  | `` | optional layer name |

## 代码示例

```lua
-- Example: paddle.nn.Dropout3D
local paddle = require "paddle"
local nn = paddle.nn

local layer = nn.Dropout3D{ p = 0.0 }
local x = paddle.ones{ 2, 2, 2, 2, 2 }
print(layer(x):shape())                     -- paddle.Size({2, 2, 2, 2, 2})
```

