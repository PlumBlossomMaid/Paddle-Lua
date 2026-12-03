# paddle.vision.models.resnet18

> 由 `tools/gen/gen_api_docs.lua` 从 `lua/paddle/vision/models/resnet.lua` 的 argrule schema 自动生成。**不要手改** —— 改 API 请改源码再重跑生成器。

`paddle.vision.models.resnet18( [pretrained], [num_classes], [width], [with_pool], [groups] )`

**参数**

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|
| `pretrained` | `boolean` |  | `false` |  |
| `num_classes` | `number` |  | `1000` |  |
| `width` | `number` |  | `64` |  |
| `with_pool` | `boolean` |  | `true` |  |
| `groups` | `number` |  | `1` |  |

## 代码示例

```lua
-- Example: paddle.vision.models.resnet18
local paddle = require "paddle"
local vision = paddle.vision

local net = vision.models.resnet18{ num_classes = 10 }
local x = paddle.ones{ 1, 3, 64, 64 }   -- small image (global average pooling adapts)
local y = net(x)
print(y:shape())                         -- paddle.Size([1, 10])
```

