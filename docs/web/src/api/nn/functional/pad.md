# paddle.nn.functional.pad

> 由 `tools/gen/gen_api_docs.lua` 从 `lua/paddle/nn/functional.lua` 的 argrule schema 自动生成。**不要手改** —— 改 API 请改源码再重跑生成器。

`paddle.nn.functional.pad( x, pad, [mode], [value], [data_format] )`

**参数**

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|
| `x` | `Tensor` | ✓ | `` | input tensor (common.py:1968) |
| `pad` | `list<number>` | ✓ | `` | (left, right[, top, bottom[, front, back]]), innermost first |
| `mode` | `string` |  | `"constant"` | constant / reflect / replicate / circular (common.py:2018) |
| `value` | `number` |  | `0.0` | fill value for mode='constant' |
| `data_format` | `Optional { string }` |  | `` | NCL/NCHW/NCDHW (default by rank) |

## 代码示例

```lua
-- Example: paddle.nn.functional.pad
local paddle = require "paddle"
local F = paddle.nn.functional

local x = paddle.full{ { 1, 1, 3, 3 }, 1.0 }   -- [N,C,H,W]

-- reflect: edge mirroring (used by metrics like SSIM); constant is the default mode
local y = F.pad{ x, { 1, 1, 1, 1 }, "reflect" }
print("pad reflect:", y:shape()[3], y:shape()[4])

local z = F.pad{ x, { 1, 1, 1, 1 }, "constant", 0.0 }
print("pad constant:", z:shape()[3], z:shape()[4])
```

