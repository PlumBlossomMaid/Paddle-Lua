# paddle.vision.models.BasicBlock

> 由 `tools/gen/gen_api_docs.lua` 从 `lua/paddle/vision/models/resnet.lua` 的 argrule schema 自动生成。**不要手改** —— 改 API 请改源码再重跑生成器。

`paddle.vision.models.BasicBlock{ inplanes, planes, [stride], [downsample], [groups], [base_width], [dilation] }`

**参数**

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|
| `inplanes` | `number` | ✓ | `` |  |
| `planes` | `number` | ✓ | `` |  |
| `stride` | `number` |  | `1` |  |
| `downsample` | `any` |  | `` | nn.Layer or nil (resnet.py:128) |
| `groups` | `number` |  | `1` |  |
| `base_width` | `number` |  | `64` |  |
| `dilation` | `number` |  | `1` |  |

## 代码示例

```lua
-- Example: paddle.vision.models.BasicBlock
local paddle = require "paddle"
local vision = paddle.vision

-- ResNet's basic residual block (used by resnet18/34)
local blk = vision.models.BasicBlock{ inplanes = 8, planes = 8 }
local x = paddle.ones{ 1, 8, 8, 8 }
local y = blk(x)
print(y:shape())                         -- paddle.Size([1, 8, 8, 8])
```

