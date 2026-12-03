# paddle.nn.functional.conv2d

> 由 `tools/gen/gen_api_docs.lua` 从 `lua/paddle/nn/functional.lua` 的 argrule schema 自动生成。**不要手改** —— 改 API 请改源码再重跑生成器。

`paddle.nn.functional.conv2d( x, weight, [bias], [stride], [padding], [dilation], [groups], [data_format] )`

**参数**

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|
| `x` | `Tensor` | ✓ | `` | input [N,C,H,W] (conv.py:786) |
| `weight` | `Tensor` | ✓ | `` | kernel [M, C/groups, kH, kW] (conv.py:787) |
| `bias` | `Tensor` |  | `` | optional bias [M] (conv.py:788) |
| `stride` | `any` |  | `1` | int or {sH, sW} (conv.py:789) |
| `padding` | `any` |  | `0` | int / {pH, pW} / {t,b,l,r} / 'SAME' / 'VALID' (conv.py:790) |
| `dilation` | `any` |  | `1` | int or {dH, dW} (conv.py:791) |
| `groups` | `number` |  | `1` | grouped conv (conv.py:792) |
| `data_format` | `string` |  | `"NCHW"` | 'NCHW' or 'NHWC' (conv.py:793) |

## 代码示例

```lua
-- Example: paddle.nn.functional.conv2d
local paddle = require "paddle"
local F = paddle.nn.functional

local x = paddle.full{ { 1, 1, 3, 3 }, 1.0 }   -- [N,C,H,W] all ones
local w = paddle.full{ { 1, 1, 2, 2 }, 1.0 }   -- 2x2 conv kernel

-- padding=1 -> output 4x4 (stride/dilation default 1, groups default 1)
local y = F.conv2d{ x, w, padding = 1 }

-- bias optional: F.conv2d{ x, w, bias = bias, padding = 1 }
print("conv2d:", y:shape()[1], y:shape()[2], y:shape()[3], y:shape()[4])
```

