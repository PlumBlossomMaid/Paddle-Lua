# paddle.vision.transforms.Compose

> 由 `tools/gen/gen_api_docs.lua` 从 `lua/paddle/vision/transforms/init.lua` 的 argrule schema 自动生成。**不要手改** —— 改 API 请改源码再重跑生成器。

`paddle.vision.transforms.Compose{ transforms }`

**参数**

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|
| `transforms` | `table` | ✓ | `` | list of callable transforms, applied in order |

## 代码示例

```lua
-- Example: paddle.vision.transforms.Compose
local paddle = require "paddle"
local insight = require "insight"
local T = paddle.vision.transforms

-- combine several transforms; applied to the input in order
local t = T.Compose{ transforms = {
  T.ToTensor{},
  T.Normalize{ mean = { 0.5, 0.5, 0.5 }, std = { 0.5, 0.5, 0.5 } },
} }
local img = insight.Array{ 64, 128, 192, 255 }:to(insight.uint8):reshape{ 2, 2, 1 }
print(table.concat(img.shape, ", "))    -- input HWC uint8 (shape is an attribute)
```

