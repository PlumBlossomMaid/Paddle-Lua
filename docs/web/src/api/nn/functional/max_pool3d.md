# paddle.nn.functional.max_pool3d

> 由 `tools/gen/gen_api_docs.lua` 从 `lua/paddle/nn/functional.lua` 的 argrule schema 自动生成。**不要手改** —— 改 API 请改源码再重跑生成器。

`paddle.nn.functional.max_pool3d( x, kernel_size, [stride], [padding], [return_mask], [ceil_mode], [dilation], [data_format] )`

**参数**

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|
| `x` | `Tensor` | ✓ | `` | 5-D [N,C,D,H,W] tensor |
| `kernel_size` | `PoolLen` | ✓ | `` | pool window (int or {D,H,W}) |
| `stride` | `PoolLen` |  | `` | stride (default kernel_size) |
| `padding` | `PoolPad` |  | `0` | 'SAME'/'VALID' / int / {D,H,W} / 6-list / pair-list |
| `return_mask` | `boolean` |  | `false` | also return max indices (1-based, C4);NCDHW only |
| `ceil_mode` | `boolean` |  | `false` | ceil output shape (pooling.py:1379) |
| `dilation` | `PoolLen` |  | `1` | dilation (pooling.py:1380) |
| `data_format` | `string` |  | `"NCDHW"` | 'NCDHW' or 'NDHWC' (pooling.py:1381) |

## 代码示例

```lua
-- Example: paddle.nn.functional.max_pool3d
local paddle = require "paddle"
local F = paddle.nn.functional

local x = paddle.full{ {1, 1, 4, 4, 4}, 1.0 }
local y = F.max_pool3d{ x = x, kernel_size = 2 }
print(y:shape())                        -- paddle.Size([1, 1, 2, 2, 2])
```

