# paddle.nn.functional.maxout

> 由 `tools/gen/gen_api_docs.lua` 从 `lua/paddle/nn/functional.lua` 的 argrule schema 自动生成。**不要手改** —— 改 API 请改源码再重跑生成器。

`paddle.nn.functional.maxout( x, groups, [axis] )`

**参数**

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|
| `x` | `Tensor` | ✓ | `` | input 4-D tensor [N,C,H,W] |
| `groups` | `number` | ✓ | `` | channel groups (required) |
| `axis` | `number` |  | `2` | channel axis, 1-based; Python default 1 (activation.py:905) |

## 代码示例

```lua
-- Example: paddle.nn.functional.maxout
local paddle = require "paddle"
local F = paddle.nn.functional

local x = paddle.full{ {1, 4, 2, 2}, 1.0 }
local y = F.maxout{ x = x, groups = 2 }  -- groups required; axis defaults to 2 (1-based)
print(y:shape())                         -- paddle.Size([1, 2, 2, 2])
```

