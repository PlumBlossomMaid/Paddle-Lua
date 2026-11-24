# paddle.nn.pooling

> 由 `tools/gen/gen_api_docs.lua` 从 `lua/paddle/nn/layers/pooling.lua` 的 argrule schema 自动生成。**不要手改** —— 改 API 请改源码再重跑生成器。

## AvgPool1D{ ... }

`AvgPool1D( kernel_size, [stride], [padding], [exclusive], [ceil_mode], [name] )`

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|
| `kernel_size` | `PoolLen` | ✓ | `` | pool window (int or {L}) |
| `stride` | `PoolLen` |  | `` | stride; nil = kernel_size (pooling.py:116) |
| `padding` | `any` |  | `0` | int / list / 'SAME' / 'VALID' (pooling.py:117) |
| `exclusive` | `boolean` |  | `true` | exclude padding in avg (pooling.py:118) |
| `ceil_mode` | `boolean` |  | `false` | ceil output shape (pooling.py:119) |
| `name` | `Optional { string }` |  | `` | optional layer name |

## AvgPool2D{ ... }

`AvgPool2D( kernel_size, [stride], [padding], [ceil_mode], [exclusive], [divisor_override], [data_format], [name] )`

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|
| `kernel_size` | `PoolLen` | ✓ | `` | pool window (int or {H,W}) |
| `stride` | `PoolLen` |  | `` | stride; nil = kernel_size (pooling.py:232) |
| `padding` | `any` |  | `0` | int / list / 'SAME' / 'VALID' (pooling.py:233) |
| `ceil_mode` | `boolean` |  | `false` | ceil output shape (pooling.py:234) |
| `exclusive` | `boolean` |  | `true` | exclude padding in avg (pooling.py:235) |
| `divisor_override` | `number` |  | `` | override division factor (pooling.py:236) |
| `data_format` | `string` |  | `"NCHW"` | 'NCHW' or 'NHWC' (pooling.py:237) |
| `name` | `Optional { string }` |  | `` | optional layer name |

## AvgPool3D{ ... }

`AvgPool3D( kernel_size, [stride], [padding], [ceil_mode], [exclusive], [divisor_override], [data_format], [name] )`

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|
| `kernel_size` | `PoolLen` | ✓ | `` | pool window (int or {D,H,W}) |
| `stride` | `PoolLen` |  | `` | stride; nil = kernel_size (pooling.py:342) |
| `padding` | `any` |  | `0` | int / list / 'SAME' / 'VALID' (pooling.py:343) |
| `ceil_mode` | `boolean` |  | `false` | ceil output shape (pooling.py:344) |
| `exclusive` | `boolean` |  | `true` | exclude padding in avg (pooling.py:345) |
| `divisor_override` | `number` |  | `` | override division factor (pooling.py:346) |
| `data_format` | `string` |  | `"NCDHW"` | 'NCDHW' or 'NDHWC' (pooling.py:347) |
| `name` | `Optional { string }` |  | `` | optional layer name |

## MaxPool1D{ ... }

`MaxPool1D( kernel_size, [stride], [padding], [return_mask], [ceil_mode], [dilation], [name] )`

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|
| `kernel_size` | `PoolLen` | ✓ | `` | pool window (int or {L}) |
| `stride` | `PoolLen` |  | `` | stride; nil = kernel_size (pooling.py:685) |
| `padding` | `any` |  | `0` | int / list / 'SAME' / 'VALID' (pooling.py:686) |
| `return_mask` | `boolean` |  | `false` | also return max indices (pooling.py:687) |
| `ceil_mode` | `boolean` |  | `false` | ceil output shape (pooling.py:688) |
| `dilation` | `PoolLen` |  | `1` | dilation (pooling.py:689) |
| `name` | `Optional { string }` |  | `` | optional layer name |

## MaxPool2D{ ... }

`MaxPool2D( kernel_size, [stride], [padding], [return_mask], [ceil_mode], [dilation], [data_format], [name] )`

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|
| `kernel_size` | `PoolLen` | ✓ | `` | pool window (int or {H,W}) |
| `stride` | `PoolLen` |  | `` | stride; nil = kernel_size (pooling.py:817) |
| `padding` | `any` |  | `0` | int / list / 'SAME' / 'VALID' (pooling.py:818) |
| `return_mask` | `boolean` |  | `false` | also return max indices (pooling.py:819) |
| `ceil_mode` | `boolean` |  | `false` | ceil output shape (pooling.py:820) |
| `dilation` | `PoolLen` |  | `1` | dilation (pooling.py:821) |
| `data_format` | `string` |  | `"NCHW"` | 'NCHW' or 'NHWC' (pooling.py:822) |
| `name` | `Optional { string }` |  | `` | optional layer name |

## MaxPool3D{ ... }

`MaxPool3D( kernel_size, [stride], [padding], [return_mask], [ceil_mode], [dilation], [data_format], [name] )`

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|
| `kernel_size` | `PoolLen` | ✓ | `` | pool window (int or {D,H,W}) |
| `stride` | `PoolLen` |  | `` | stride; nil = kernel_size (pooling.py:940) |
| `padding` | `any` |  | `0` | int / list / 'SAME' / 'VALID' (pooling.py:941) |
| `return_mask` | `boolean` |  | `false` | also return max indices;NCDHW only (pooling.py:942) |
| `ceil_mode` | `boolean` |  | `false` | ceil output shape (pooling.py:943) |
| `dilation` | `PoolLen` |  | `1` | dilation (pooling.py:944) |
| `data_format` | `string` |  | `"NCDHW"` | 'NCDHW' or 'NDHWC' (pooling.py:945) |
| `name` | `Optional { string }` |  | `` | optional layer name |

## AdaptiveAvgPool1D{ ... }

`AdaptiveAvgPool1D( output_size, [name] )`

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|
| `output_size` | `PoolLen` | ✓ | `` | target L (int or {L}) |
| `name` | `Optional { string }` |  | `` | optional layer name |

## AdaptiveAvgPool2D{ ... }

`AdaptiveAvgPool2D( output_size, [data_format], [name] )`

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|
| `output_size` | `PoolLen` | ✓ | `` | target {H,W} (int = both) |
| `data_format` | `string` |  | `"NCHW"` | 'NCHW' or 'NHWC' (pooling.py:1115) |
| `name` | `Optional { string }` |  | `` | optional layer name |

## AdaptiveAvgPool3D{ ... }

`AdaptiveAvgPool3D( output_size, [data_format], [name] )`

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|
| `output_size` | `PoolLen` | ✓ | `` | target {D,H,W} (int = all) |
| `data_format` | `string` |  | `"NCDHW"` | 'NCDHW' or 'NDHWC' (pooling.py:1222) |
| `name` | `Optional { string }` |  | `` | optional layer name |

## AdaptiveMaxPool1D{ ... }

`AdaptiveMaxPool1D( output_size, [return_mask], [name] )`

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|
| `output_size` | `PoolLen` | ✓ | `` | target L (int or {L}) |
| `return_mask` | `boolean` |  | `false` | also return max indices (pooling.py:1327) |
| `name` | `Optional { string }` |  | `` | optional layer name |

## AdaptiveMaxPool2D{ ... }

`AdaptiveMaxPool2D( output_size, [return_mask], [name] )`

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|
| `output_size` | `PoolLen` | ✓ | `` | target {H,W} (int = both) |
| `return_mask` | `boolean` |  | `false` | also return max indices (pooling.py:1422) |
| `name` | `Optional { string }` |  | `` | optional layer name |

## AdaptiveMaxPool3D{ ... }

`AdaptiveMaxPool3D( output_size, [return_mask], [name] )`

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|
| `output_size` | `PoolLen` | ✓ | `` | target {D,H,W} (int = all) |
| `return_mask` | `boolean` |  | `false` | also return max indices |
| `name` | `Optional { string }` |  | `` | optional layer name |

