# paddle.minimum

> 由 `tools/gen/gen_api_docs.lua` 从 `lua/paddle/top_ops.lua` 的 argrule schema 自动生成。**不要手改** —— 改 API 请改源码再重跑生成器。

`paddle.minimum( x, y )`

**参数**

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|
| `x` | `Tensor` | ✓ | `` | first tensor |
| `y` | `Tensor` | ✓ | `` | second tensor |

## 代码示例

```lua
-- Example: paddle.minimumlocal paddle = require "paddle"

local a = paddle.full{ {2, 2}, 5.0 }
local b = paddle.full{ {2, 2}, 3.0 }
local y = paddle.minimum{ a, b }   -- 逐元素 min(a,b)print(y:item(1))                                   -- 3.0
```

