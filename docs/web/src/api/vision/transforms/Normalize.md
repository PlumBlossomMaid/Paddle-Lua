# paddle.vision.transforms.Normalize

> 由 `tools/gen/gen_api_docs.lua` 从 `lua/paddle/vision/transforms/init.lua` 的 argrule schema 自动生成。**不要手改** —— 改 API 请改源码再重跑生成器。

`paddle.vision.transforms.Normalize{ mean, std, [data_format] }`

**参数**

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|
| `mean` | `Union{ number, table }` | ✓ | `` | mean per channel (scalar = same for all, expanded to 3) |
| `std` | `Union{ number, table }` | ✓ | `` | std per channel (scalar = same for all, expanded to 3) |
| `data_format` | `string` |  | `"CHW"` | 'CHW' (default) or 'HWC' |

## 代码示例

```lua
-- Example: paddle.vision.transforms.Normalize
local paddle = require "paddle"
local insight = require "insight"
local T = paddle.vision.transforms

local img = insight.Array{ 64, 128, 192, 255 }:to(insight.uint8):reshape{ 2, 2, 1 }
local t = T.Normalize{ mean = { 128 }, std = { 64 }, data_format = "HWC" }(img)
print(table.concat(t.shape, ", "))       -- 2, 2, 1 (Insight-level op, shape is an attribute)
```

