# paddle.nn.functional.prelu

> 由 `tools/gen/gen_api_docs.lua` 从 `lua/paddle/nn/functional.lua` 的 argrule schema 自动生成。**不要手改** —— 改 API 请改源码再重跑生成器。

`paddle.nn.functional.prelu( x, weight, [data_format] )`

**参数**

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|
| `x` | `Tensor` | ✓ | `` | input tensor |
| `weight` | `Tensor` | ✓ | `` | learnable slope; numel==1 -> 'all', else per-channel |
| `data_format` | `string` |  | `"NCHW"` | NC/NCL/NCHW/NCDHW/NLC/NHWC/NDHWC |

## 代码示例

```lua
-- Example: paddle.nn.functional.prelu
local paddle = require "paddle"
local F = paddle.nn.functional

local x = paddle.full{ {2, 2}, 1.0 }
local w = paddle.full{ {1}, 0.25 }     -- numel==1: all channels share slope
local y = F.prelu{ x = x, weight = w }
print(y:shape())                        -- paddle.Size({2, 2})
```

