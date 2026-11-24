# paddle.vision.transforms

> 由 `tools/gen/gen_api_docs.lua` 从 `lua/paddle/vision/transforms/init.lua` 的 argrule schema 自动生成。**不要手改** —— 改 API 请改源码再重跑生成器。

## Compose{ ... }

`Compose( transforms )`

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|
| `transforms` | `table` | ✓ | `` | list of callable transforms, applied in order |

## ToTensor{ ... }

`ToTensor( [data_format] )`

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|
| `data_format` | `string` |  | `"CHW"` | 'CHW' (default) or 'HWC' |

## Normalize{ ... }

`Normalize( mean, std, [data_format] )`

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|
| `mean` | `Union{ number, table }` | ✓ | `` | mean per channel (scalar = same for all, expanded to 3) |
| `std` | `Union{ number, table }` | ✓ | `` | std per channel (scalar = same for all, expanded to 3) |
| `data_format` | `string` |  | `"CHW"` | 'CHW' (default) or 'HWC' |

## Resize{ ... }

`Resize( size, [interpolation] )`

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|
| `size` | `Union{ number, table }` | ✓ | `` | int = short-edge match; {h,w} = exact output size |
| `interpolation` | `string` |  | `"bilinear"` | 'nearest' or 'bilinear' (default) |

## RandomHorizontalFlip{ ... }

`RandomHorizontalFlip( [prob] )`

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|
| `prob` | `number` |  | `0.5` | flip probability in [0,1] (transforms.py:786) |

## RandomCrop{ ... }

`RandomCrop( size, [padding], [fill], [padding_mode] )`

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|
| `size` | `Union{ number, table }` | ✓ | `` | crop size: int = square (size,size), or {height,width}  |
| `padding` | `any` |  | `` | int = all borders, or {left,top,right,bottom}; nil = no pad  |
| `fill` | `number` |  | `0` | constant fill value for padding (transforms.py:1378) |
| `padding_mode` | `string` |  | `"constant"` | 'constant' (v1 only; edge/reflect/symmetric not implemented) |

