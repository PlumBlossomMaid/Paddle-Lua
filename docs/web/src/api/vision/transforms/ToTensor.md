# paddle.vision.transforms.ToTensor

> 由 `tools/gen/gen_api_docs.lua` 从 `lua/paddle/vision/transforms/init.lua` 的 argrule schema 自动生成。**不要手改** —— 改 API 请改源码再重跑生成器。

`paddle.vision.transforms.ToTensor{ [data_format] }`

**参数**

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|
| `data_format` | `string` |  | `"CHW"` | 'CHW' (default) or 'HWC' |

## 代码示例

```lua
-- Example: paddle.vision.transforms.ToTensor
local paddle = require "paddle"
local insight = require "insight"
local T = paddle.vision.transforms

-- HWC uint8 -> CHW float32(/255)
local img = insight.Array{ 0, 64, 128, 255 }:to(insight.uint8):reshape{ 2, 2, 1 }
local t = T.ToTensor{}(img)
print(t:shape())                         -- paddle.Size([1, 2, 2])(CHW)
```

