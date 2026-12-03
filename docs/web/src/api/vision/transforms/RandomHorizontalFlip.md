# paddle.vision.transforms.RandomHorizontalFlip

> 由 `tools/gen/gen_api_docs.lua` 从 `lua/paddle/vision/transforms/init.lua` 的 argrule schema 自动生成。**不要手改** —— 改 API 请改源码再重跑生成器。

`paddle.vision.transforms.RandomHorizontalFlip{ [prob] }`

**参数**

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|
| `prob` | `number` |  | `0.5` | flip probability in [0,1] (transforms.py:786) |

## 代码示例

```lua
-- Example: paddle.vision.transforms.RandomHorizontalFlip
local paddle = require "paddle"
local insight = require "insight"
local T = paddle.vision.transforms

local img = insight.Array{ 0, 64, 128, 192 }:to(insight.uint8):reshape{ 2, 2, 1 }
local out = T.RandomHorizontalFlip{ prob = 0.0 }(img)   -- prob=0: no flip (deterministic)
print(table.concat(out.shape, ", "))                    -- 2, 2, 1
```

