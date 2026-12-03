# paddle.unsqueeze

> 由 `tools/gen/gen_api_docs.lua` 从 `lua/paddle/top_ops.lua` 的 argrule schema 自动生成。**不要手改** —— 改 API 请改源码再重跑生成器。

`paddle.unsqueeze( x, [axis] )`

**参数**

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|
| `x` | `Tensor` | ✓ | `` | input tensor |
| `axis` | `any` |  | `` | 1-based axis (scalar or list) to insert as size-1 |

## 代码示例

```lua
-- Example: paddle.unsqueeze
local paddle = require "paddle"

local x = paddle.full{ {2, 3}, 1.0 }
local y = paddle.unsqueeze{ x = x, axis = 1 }     -- 1-based axis
print(y:shape())                                   -- paddle.Size([1, 2, 3])
```

