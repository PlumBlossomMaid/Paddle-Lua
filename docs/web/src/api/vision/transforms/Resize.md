# paddle.vision.transforms.Resize

> 由 `tools/gen/gen_api_docs.lua` 从 `lua/paddle/vision/transforms/init.lua` 的 argrule schema 自动生成。**不要手改** —— 改 API 请改源码再重跑生成器。

`paddle.vision.transforms.Resize{ size, [interpolation] }`

**参数**

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|
| `size` | `Union{ number, table }` | ✓ | `` | int = short-edge match; {h,w} = exact output size |
| `interpolation` | `string` |  | `"bilinear"` | 'nearest' or 'bilinear' (default) |

## 代码示例

```lua
-- Example: paddle.vision.transforms.Resize
local paddle = require "paddle"
local insight = require "insight"
local T = paddle.vision.transforms

local img = insight.Array{ 0, 64, 128, 255 }:to(insight.uint8):reshape{ 2, 2, 1 }
local out = T.Resize{ size = { 4, 4 }, interpolation = "nearest" }(img)
print(out:shape())                       -- {4, 4, 1}
```

