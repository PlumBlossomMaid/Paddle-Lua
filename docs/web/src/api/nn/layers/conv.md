# paddle.nn.conv

> 由 `tools/gen/gen_api_docs.lua` 从 `lua/paddle/nn/layers/conv.lua` 的 argrule schema 自动生成。**不要手改** —— 改 API 请改源码再重跑生成器。

## Conv1D{ ... }

`Conv1D( in_channels, out_channels, kernel_size, [stride], [padding], [dilation], [groups], [padding_mode], [weight_attr], [bias_attr], [data_format], [output_padding], [bias], [name] )`

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|
| `in_channels` | `number` | ✓ | `` | input channels |
| `out_channels` | `number` | ✓ | `` | output channels |
| `kernel_size` | `IntOrList` | ✓ | `` | kernel (int or list) |
| `stride` | `IntOrList` |  | `1` |  |
| `padding` | `any` |  | `0` | int / list / 'SAME' / 'VALID'(空间偏移,非索引) |
| `dilation` | `IntOrList` |  | `1` |  |
| `groups` | `number` |  | `1` |  |
| `padding_mode` | `string` |  | `"zeros"` | 'zeros' only (reflect 等 F.pad 链后续批) |
| `weight_attr` | `any` |  | `` | initializer (v2, 同 Linear) |
| `bias_attr` | `any` |  | `` | false = no bias |
| `data_format` | `string` |  | `valid_fmts[1]` |  |
| `output_padding` | `IntOrList` |  | `0` | transpose only; ignored for conv |
| `bias` | `boolean` |  | `true` | bias=False → bias_attr=false (conv.py:846) |
| `name` | `Optional { string }` |  | `` |  |

## Conv1DTranspose{ ... }

`Conv1DTranspose( in_channels, out_channels, kernel_size, [stride], [padding], [dilation], [groups], [padding_mode], [weight_attr], [bias_attr], [data_format], [output_padding], [bias], [name] )`

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|
| `in_channels` | `number` | ✓ | `` | input channels |
| `out_channels` | `number` | ✓ | `` | output channels |
| `kernel_size` | `IntOrList` | ✓ | `` | kernel (int or list) |
| `stride` | `IntOrList` |  | `1` |  |
| `padding` | `any` |  | `0` | int / list / 'SAME' / 'VALID'(空间偏移,非索引) |
| `dilation` | `IntOrList` |  | `1` |  |
| `groups` | `number` |  | `1` |  |
| `padding_mode` | `string` |  | `"zeros"` | 'zeros' only (reflect 等 F.pad 链后续批) |
| `weight_attr` | `any` |  | `` | initializer (v2, 同 Linear) |
| `bias_attr` | `any` |  | `` | false = no bias |
| `data_format` | `string` |  | `valid_fmts[1]` |  |
| `output_padding` | `IntOrList` |  | `0` | transpose only; ignored for conv |
| `bias` | `boolean` |  | `true` | bias=False → bias_attr=false (conv.py:846) |
| `name` | `Optional { string }` |  | `` |  |

## Conv2D{ ... }

`Conv2D( in_channels, out_channels, kernel_size, [stride], [padding], [dilation], [groups], [padding_mode], [weight_attr], [bias_attr], [data_format], [output_padding], [bias], [name] )`

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|
| `in_channels` | `number` | ✓ | `` | input channels |
| `out_channels` | `number` | ✓ | `` | output channels |
| `kernel_size` | `IntOrList` | ✓ | `` | kernel (int or list) |
| `stride` | `IntOrList` |  | `1` |  |
| `padding` | `any` |  | `0` | int / list / 'SAME' / 'VALID'(空间偏移,非索引) |
| `dilation` | `IntOrList` |  | `1` |  |
| `groups` | `number` |  | `1` |  |
| `padding_mode` | `string` |  | `"zeros"` | 'zeros' only (reflect 等 F.pad 链后续批) |
| `weight_attr` | `any` |  | `` | initializer (v2, 同 Linear) |
| `bias_attr` | `any` |  | `` | false = no bias |
| `data_format` | `string` |  | `valid_fmts[1]` |  |
| `output_padding` | `IntOrList` |  | `0` | transpose only; ignored for conv |
| `bias` | `boolean` |  | `true` | bias=False → bias_attr=false (conv.py:846) |
| `name` | `Optional { string }` |  | `` |  |

## Conv2DTranspose{ ... }

`Conv2DTranspose( in_channels, out_channels, kernel_size, [stride], [padding], [dilation], [groups], [padding_mode], [weight_attr], [bias_attr], [data_format], [output_padding], [bias], [name] )`

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|
| `in_channels` | `number` | ✓ | `` | input channels |
| `out_channels` | `number` | ✓ | `` | output channels |
| `kernel_size` | `IntOrList` | ✓ | `` | kernel (int or list) |
| `stride` | `IntOrList` |  | `1` |  |
| `padding` | `any` |  | `0` | int / list / 'SAME' / 'VALID'(空间偏移,非索引) |
| `dilation` | `IntOrList` |  | `1` |  |
| `groups` | `number` |  | `1` |  |
| `padding_mode` | `string` |  | `"zeros"` | 'zeros' only (reflect 等 F.pad 链后续批) |
| `weight_attr` | `any` |  | `` | initializer (v2, 同 Linear) |
| `bias_attr` | `any` |  | `` | false = no bias |
| `data_format` | `string` |  | `valid_fmts[1]` |  |
| `output_padding` | `IntOrList` |  | `0` | transpose only; ignored for conv |
| `bias` | `boolean` |  | `true` | bias=False → bias_attr=false (conv.py:846) |
| `name` | `Optional { string }` |  | `` |  |

## Conv3D{ ... }

`Conv3D( in_channels, out_channels, kernel_size, [stride], [padding], [dilation], [groups], [padding_mode], [weight_attr], [bias_attr], [data_format], [output_padding], [bias], [name] )`

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|
| `in_channels` | `number` | ✓ | `` | input channels |
| `out_channels` | `number` | ✓ | `` | output channels |
| `kernel_size` | `IntOrList` | ✓ | `` | kernel (int or list) |
| `stride` | `IntOrList` |  | `1` |  |
| `padding` | `any` |  | `0` | int / list / 'SAME' / 'VALID'(空间偏移,非索引) |
| `dilation` | `IntOrList` |  | `1` |  |
| `groups` | `number` |  | `1` |  |
| `padding_mode` | `string` |  | `"zeros"` | 'zeros' only (reflect 等 F.pad 链后续批) |
| `weight_attr` | `any` |  | `` | initializer (v2, 同 Linear) |
| `bias_attr` | `any` |  | `` | false = no bias |
| `data_format` | `string` |  | `valid_fmts[1]` |  |
| `output_padding` | `IntOrList` |  | `0` | transpose only; ignored for conv |
| `bias` | `boolean` |  | `true` | bias=False → bias_attr=false (conv.py:846) |
| `name` | `Optional { string }` |  | `` |  |

## Conv3DTranspose{ ... }

`Conv3DTranspose( in_channels, out_channels, kernel_size, [stride], [padding], [dilation], [groups], [padding_mode], [weight_attr], [bias_attr], [data_format], [output_padding], [bias], [name] )`

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|
| `in_channels` | `number` | ✓ | `` | input channels |
| `out_channels` | `number` | ✓ | `` | output channels |
| `kernel_size` | `IntOrList` | ✓ | `` | kernel (int or list) |
| `stride` | `IntOrList` |  | `1` |  |
| `padding` | `any` |  | `0` | int / list / 'SAME' / 'VALID'(空间偏移,非索引) |
| `dilation` | `IntOrList` |  | `1` |  |
| `groups` | `number` |  | `1` |  |
| `padding_mode` | `string` |  | `"zeros"` | 'zeros' only (reflect 等 F.pad 链后续批) |
| `weight_attr` | `any` |  | `` | initializer (v2, 同 Linear) |
| `bias_attr` | `any` |  | `` | false = no bias |
| `data_format` | `string` |  | `valid_fmts[1]` |  |
| `output_padding` | `IntOrList` |  | `0` | transpose only; ignored for conv |
| `bias` | `boolean` |  | `true` | bias=False → bias_attr=false (conv.py:846) |
| `name` | `Optional { string }` |  | `` |  |

