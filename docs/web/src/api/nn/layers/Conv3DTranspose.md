# paddle.nn.Conv3DTranspose

> 由 `tools/gen/gen_api_docs.lua` 从 `lua/paddle/nn/layers/conv.lua` 的 argrule schema 自动生成。**不要手改** —— 改 API 请改源码再重跑生成器。

`paddle.nn.Conv3DTranspose{ in_channels, out_channels, kernel_size, [stride], [padding], [dilation], [groups], [padding_mode], [weight_attr], [bias_attr], [data_format], [output_padding], [bias], [name] }`

**参数**

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|
| `in_channels` | `number` | ✓ | `` | input channels |
| `out_channels` | `number` | ✓ | `` | output channels |
| `kernel_size` | `IntOrList` | ✓ | `` | kernel (int or list) |
| `stride` | `IntOrList` |  | `1` |  |
| `padding` | `any` |  | `0` | int / list / 'SAME' / 'VALID' (spatial offset, not an index) |
| `dilation` | `IntOrList` |  | `1` |  |
| `groups` | `number` |  | `1` |  |
| `padding_mode` | `string` |  | `"zeros"` | 'zeros' only (reflect etc. via the F.pad chain in a later batch) |
| `weight_attr` | `any` |  | `` | initializer (v2, same as Linear) |
| `bias_attr` | `any` |  | `` | false = no bias |
| `data_format` | `string` |  | `valid_fmts[1]` |  |
| `output_padding` | `IntOrList` |  | `0` | transpose only; ignored for conv |
| `bias` | `boolean` |  | `true` | bias=False → bias_attr=false (conv.py:846) |
| `name` | `Optional { string }` |  | `` |  |

## 代码示例

```lua
-- Example: paddle.nn.Conv3DTranspose
local paddle = require "paddle"
local nn = paddle.nn

local conv = nn.Conv3DTranspose{ in_channels = 2, out_channels = 4, kernel_size = 3, padding = 1 }
local x = paddle.ones{ 1, 2, 4, 4, 4 }
print(conv(x):shape())                      -- paddle.Size([1, 4, 4, 4, 4])
```

