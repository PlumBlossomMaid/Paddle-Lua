# paddle.vision.transforms.RandomCrop

> 由 `tools/gen/gen_api_docs.lua` 从 `lua/paddle/vision/transforms/init.lua` 的 argrule schema 自动生成。**不要手改** —— 改 API 请改源码再重跑生成器。

`paddle.vision.transforms.RandomCrop{ size, [padding], [fill], [padding_mode] }`

**参数**

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|
| `size` | `Union{ number, table }` | ✓ | `` | crop size: int = square (size,size), or {height,width}  |
| `padding` | `any` |  | `` | int = all borders, or {left,top,right,bottom}; nil = no pad  |
| `fill` | `number` |  | `0` | constant fill value for padding (transforms.py:1378) |
| `padding_mode` | `string` |  | `"constant"` | 'constant' (v1 only; edge/reflect/symmetric not implemented) |

## 代码示例

```lua
-- Example: paddle.vision.transforms.RandomCrop
local paddle = require "paddle"
local insight = require "insight"
local T = paddle.vision.transforms

local img = insight.Array{ 0, 64, 128, 192 }:to(insight.uint8):reshape{ 2, 2, 1 }
local out = T.RandomCrop{ size = 2 }(img)
print(out:shape())                        -- {2, 2, 1}
```

