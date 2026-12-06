# paddle.nn.functional.adaptive_avg_pool3d

> 由 `tools/gen/gen_api_docs.lua` 从 `lua/paddle/nn/functional.lua` 的 argrule schema 自动生成。**不要手改** —— 改 API 请改源码再重跑生成器。

`paddle.nn.functional.adaptive_avg_pool3d( x, output_size, [data_format] )`

**参数**

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|
| `x` | `Tensor` | ✓ | `` | 5-D [N,C,D,H,W] tensor |
| `output_size` | `PoolLen` | ✓ | `` | target {D,H,W} (int = all) |
| `data_format` | `string` |  | `"NCDHW"` | 'NCDHW' or 'NDHWC' (pooling.py:1776) |

## 代码示例

```lua
-- Example: paddle.nn.functional.adaptive_avg_pool3d
local paddle = require "paddle"
local F = paddle.nn.functional

local x = paddle.full{ {1, 1, 4, 4, 4}, 1.0 }
local y = F.adaptive_avg_pool3d{ x = x, output_size = 2 }
print(y:shape())                        -- paddle.Size({1, 1, 2, 2, 2})
```

