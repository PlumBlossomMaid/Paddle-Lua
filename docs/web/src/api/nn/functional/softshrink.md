# paddle.nn.functional.softshrink

> 由 `tools/gen/gen_api_docs.lua` 从 `lua/paddle/nn/functional.lua` 的 argrule schema 自动生成。**不要手改** —— 改 API 请改源码再重跑生成器。

`paddle.nn.functional.softshrink( x, [threshold] )`

**参数**

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|
| `x` | `Tensor` | ✓ | `` | input tensor |
| `threshold` | `number` |  | `0.5` | shrink threshold, Python default 0.5 (activation.py:1399) |

## 代码示例

```lua
-- Example: paddle.nn.functional.softshrink
local paddle = require "paddle"
local F = paddle.nn.functional

local x = paddle.full{ {2, 2}, 1.0 }   -- positive input, avoids log/sqrt domain issues
local y = F.softshrink(x)                       -- or table call F.softshrink{ x = x }
print(y:shape())                        -- paddle.Size([2, 2])
```

