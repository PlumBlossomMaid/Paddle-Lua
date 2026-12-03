# paddle.vision.models.ResNet

> 由 `tools/gen/gen_api_docs.lua` 从 `lua/paddle/vision/models/resnet.lua` 的 argrule schema 自动生成。**不要手改** —— 改 API 请改源码再重跑生成器。

`paddle.vision.models.ResNet{ Block, [depth], [width], [num_classes], [with_pool], [groups] }`

**参数**

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|
| `Block` | `table` | ✓ | `` | BasicBlock or BottleneckBlock class |
| `depth` | `number` |  | `50` |  |
| `width` | `number` |  | `64` |  |
| `num_classes` | `number` |  | `1000` |  |
| `with_pool` | `boolean` |  | `true` |  |
| `groups` | `number` |  | `1` |  |

## 代码示例

```lua
-- Example: paddle.vision.models.ResNet
local paddle = require "paddle"
local vision = paddle.vision

-- a ResNet of custom depth built from BasicBlock (equivalent to resnet18's skeleton)
local net = vision.models.ResNet{
  Block = vision.models.BasicBlock,
  depth = 18,
  num_classes = 10,
}
local x = paddle.ones{ 1, 3, 64, 64 }
local y = net(x)
print(y:shape())                         -- paddle.Size([1, 10])
```

