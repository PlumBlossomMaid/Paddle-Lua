# paddle.nn.functional.hardtanh

> 由 `tools/gen/gen_api_docs.lua` 从 `lua/paddle/nn/functional.lua` 的 argrule schema 自动生成。**不要手改** —— 改 API 请改源码再重跑生成器。

`paddle.nn.functional.hardtanh( x, [min], [max] )`

**参数**

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|
| `x` | `Tensor` | ✓ | `` | input tensor |
| `min` | `number` |  | `-1.0` | lower clamp (activation.py:258) |
| `max` | `number` |  | `1.0` | upper clamp (activation.py:259) |

## 代码示例

```lua
-- Example: paddle.nn.functional.hardtanh
local paddle = require "paddle"
local F = paddle.nn.functional

local x = paddle.full{ {2, 2}, 1.0 }   -- positive input, avoids log/sqrt domain issues
local y = F.hardtanh(x)                       -- or table call F.hardtanh{ x = x }
print(y:shape())                        -- paddle.Size([2, 2])
```

