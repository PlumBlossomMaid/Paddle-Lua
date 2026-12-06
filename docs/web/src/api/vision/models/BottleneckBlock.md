# paddle.vision.models.BottleneckBlock

> 由 `tools/gen/gen_api_docs.lua` 从 `lua/paddle/vision/models/resnet.lua` 的 argrule schema 自动生成。**不要手改** —— 改 API 请改源码再重跑生成器。

`paddle.vision.models.BottleneckBlock{ inplanes, planes, [stride], [downsample], [groups], [base_width], [dilation] }`

**参数**

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|
| `inplanes` | `number` | ✓ | `` |  |
| `planes` | `number` | ✓ | `` |  |
| `stride` | `number` |  | `1` |  |
| `downsample` | `any` |  | `` |  |
| `groups` | `number` |  | `1` |  |
| `base_width` | `number` |  | `64` |  |
| `dilation` | `number` |  | `1` |  |

## 代码示例

```lua
-- Example: paddle.vision.models.BottleneckBlock
local paddle = require "paddle"
local vision = paddle.vision

-- 1x1 -> 3x3 -> 1x1 bottleneck (used by resnet50/101/152); inplanes must
-- equal planes*expansion (otherwise the shortcut path has no downsample and broadcast fails,
-- matching resnet.py:244-278 and _make_layer's downsample decision)
local blk = vision.models.BottleneckBlock{ inplanes = 32, planes = 8 }
local x = paddle.ones{ 1, 32, 8, 8 }
local y = blk(x)
print(y:shape())                         -- paddle.Size({1, 32, 8, 8})(planes*4)
```

