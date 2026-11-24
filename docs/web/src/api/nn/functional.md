# paddle.nn.functional

> 由 `tools/gen/gen_api_docs.lua` 从 `lua/paddle/nn/functional.lua` 的 argrule schema 自动生成。**不要手改** —— 改 API 请改源码再重跑生成器。

## paddle.relu

`paddle.relu( x, [inplace] )`

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|
| `x` | `Tensor` | ✓ | `` | input tensor |
| `inplace` | `boolean` |  | `false` | in-place variant (generator M2) |

## paddle.leaky_relu

`paddle.leaky_relu( x, [negative_slope], [inplace] )`

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|
| `x` | `Tensor` | ✓ | `` | input tensor |
| `negative_slope` | `number` |  | `0.01` | slope for x < 0 (Python default 0.01, activation.py:475) |
| `inplace` | `boolean` |  | `false` | in-place variant (generator M2) |

## paddle.silu

`paddle.silu( x, [inplace] )`

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|
| `x` | `Tensor` | ✓ | `` | input tensor |
| `inplace` | `boolean` |  | `false` | in-place variant (generator M2) |

## paddle.sigmoid

`paddle.sigmoid( x )`

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|
| `x` | `Tensor` | ✓ | `` | input tensor |

## paddle.tanh

`paddle.tanh( x )`

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|
| `x` | `Tensor` | ✓ | `` | input tensor |

## paddle.gelu

`paddle.gelu( x, [approximate] )`

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|
| `x` | `Tensor` | ✓ | `` | input tensor |
| `approximate` | `boolean` |  | `false` | use tanh approximation (yaml default false, ops.yaml:2579) |

## paddle.softmax

`paddle.softmax( x, [axis] )`

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|
| `x` | `Tensor` | ✓ | `` | input tensor |
| `axis` | `number` |  | `-1` | softmax axis, 1-based, negative counts from the end (C4) |

## paddle.log_softmax

`paddle.log_softmax( x, [axis] )`

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|
| `x` | `Tensor` | ✓ | `` | input tensor |
| `axis` | `number` |  | `-1` | log-softmax axis, 1-based, negative from the end (C4) |

## paddle.softplus

`paddle.softplus( x, [beta], [threshold] )`

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|
| `x` | `Tensor` | ✓ | `` | input tensor |
| `beta` | `number` |  | `1.0` | softplus beta (yaml default, ops.yaml:5238) |
| `threshold` | `number` |  | `20.0` | softplus threshold (yaml default 20.0, NOT the _ops default 2.0) |

## paddle.hardswish

`paddle.hardswish( x, [inplace] )`

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|
| `x` | `Tensor` | ✓ | `` | input tensor |
| `inplace` | `boolean` |  | `false` | in-place variant (generator M2) |

## paddle.elu

`paddle.elu( x, [alpha], [inplace] )`

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|
| `x` | `Tensor` | ✓ | `` | input tensor |
| `alpha` | `number` |  | `1.0` | ELU alpha (activation.py:117) |
| `inplace` | `boolean` |  | `false` | in-place variant (generator M2) |

## paddle.celu

`paddle.celu( x, [alpha], [inplace] )`

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|
| `x` | `Tensor` | ✓ | `` | input tensor |
| `alpha` | `number` |  | `1.0` | CELU alpha (activation.py:48) |
| `inplace` | `boolean` |  | `false` | in-place variant (generator M2) |

## paddle.relu6

`paddle.relu6( x, [inplace] )`

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|
| `x` | `Tensor` | ✓ | `` | input tensor |
| `inplace` | `boolean` |  | `false` | in-place variant (generator M2) |

## paddle.hardtanh

`paddle.hardtanh( x, [min], [max] )`

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|
| `x` | `Tensor` | ✓ | `` | input tensor |
| `min` | `number` |  | `-1.0` | lower clamp (activation.py:258) |
| `max` | `number` |  | `1.0` | upper clamp (activation.py:259) |

## paddle.hardsigmoid

`paddle.hardsigmoid( x, [slope], [offset], [inplace] )`

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|
| `x` | `Tensor` | ✓ | `` | input tensor |
| `slope` | `number` |  | `0.1666667` | hardsigmoid slope (activation.py:328) |
| `offset` | `number` |  | `0.5` | hardsigmoid offset (activation.py:329) |
| `inplace` | `boolean` |  | `false` | in-place variant (generator M2) |

## paddle.thresholded_relu

`paddle.thresholded_relu( x, [threshold], [value] )`

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|
| `x` | `Tensor` | ✓ | `` | input tensor |
| `threshold` | `number` |  | `1.0` | activation threshold (activation.py:1654) |
| `value` | `number` |  | `0.0` | output value below threshold (activation.py:1655) |

## paddle.selu

`paddle.selu( x, [scale], [alpha], [inplace] )`

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|
| `x` | `Tensor` | ✓ | `` | input tensor |
| `scale` | `number` |  | `1.0507009873554805` | selu scale (activation.py:1041) |
| `alpha` | `number` |  | `1.6732632423543772` | selu alpha (activation.py:1042) |
| `inplace` | `boolean` |  | `false` | in-place variant (generator M2) |

## paddle.softsign

`paddle.softsign( x )`

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|
| `x` | `Tensor` | ✓ | `` | input tensor |

## paddle.tanhshrink

`paddle.tanhshrink( x )`

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|
| `x` | `Tensor` | ✓ | `` | input tensor |

## paddle.swish

`paddle.swish( x, [inplace] )`

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|
| `x` | `Tensor` | ✓ | `` | input tensor |
| `inplace` | `boolean` |  | `false` | in-place variant (generator M2) |

## paddle.log_sigmoid

`paddle.log_sigmoid( x )`

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|
| `x` | `Tensor` | ✓ | `` | input tensor |

## paddle.mish

`paddle.mish( x, [inplace] )`

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|
| `x` | `Tensor` | ✓ | `` | input tensor |
| `inplace` | `boolean` |  | `false` | in-place variant (generator M2) |

## paddle.softshrink

`paddle.softshrink( x, [threshold] )`

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|
| `x` | `Tensor` | ✓ | `` | input tensor |
| `threshold` | `number` |  | `0.5` | shrink threshold, Python default 0.5 (activation.py:1399) |

## paddle.hardshrink

`paddle.hardshrink( x, [threshold] )`

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|
| `x` | `Tensor` | ✓ | `` | input tensor |
| `threshold` | `number` |  | `0.5` | shrink threshold, Python default 0.5 (activation.py:306) |

## paddle.maxout

`paddle.maxout( x, groups, [axis] )`

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|
| `x` | `Tensor` | ✓ | `` | input 4-D tensor [N,C,H,W] |
| `groups` | `number` | ✓ | `` | channel groups (required) |
| `axis` | `number` |  | `2` | channel axis, 1-based; Python default 1 (activation.py:905) |

## paddle.prelu

`paddle.prelu( x, weight, [data_format] )`

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|
| `x` | `Tensor` | ✓ | `` | input tensor |
| `weight` | `Tensor` | ✓ | `` | learnable slope; numel==1 -> 'all', else per-channel |
| `data_format` | `string` |  | `"NCHW"` | NC/NCL/NCHW/NCDHW/NLC/NHWC/NDHWC |

## paddle.rrelu

`paddle.rrelu( x, [lower], [upper], [training], [inplace] )`

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|
| `x` | `Tensor` | ✓ | `` | input tensor |
| `lower` | `number` |  | `1 / 8` | lower bound (activation.py:672) |
| `upper` | `number` |  | `1 / 3` | upper bound (activation.py:673) |
| `training` | `boolean` |  | `true` | train mode; is_test = not training (activation.py:777) |
| `inplace` | `boolean` |  | `false` | in-place variant (generator M2) |

## paddle.gumbel_softmax

`paddle.gumbel_softmax( x, [temperature], [hard], [axis] )`

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|
| `x` | `Tensor` | ✓ | `` | logits tensor |
| `temperature` | `number` |  | `1.0` | softmax temperature (activation.py:1926) |
| `hard` | `boolean` |  | `false` | hard one-hot sample (activation.py:1927) |
| `axis` | `number` |  | `-1` | softmax axis, 1-based, negative from the end (C4) |

## paddle.avg_pool1d

`paddle.avg_pool1d( x, kernel_size, [stride], [padding], [exclusive], [ceil_mode] )`

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|
| `x` | `Tensor` | ✓ | `` | 3-D [N,C,L] tensor (NCL) |
| `kernel_size` | `PoolLen` | ✓ | `` | pool window (int or {L}) |
| `stride` | `PoolLen` |  | `` | stride (default kernel_size) |
| `padding` | `PoolPad` |  | `0` | 'SAME'/'VALID' / int / {L} / 2-list / pair-list |
| `exclusive` | `boolean` |  | `true` | exclude padding in avg (pooling.py:258) |
| `ceil_mode` | `boolean` |  | `false` | ceil output shape (pooling.py:259) |

## paddle.max_pool1d

`paddle.max_pool1d( x, kernel_size, [stride], [padding], [return_mask], [ceil_mode], [dilation] )`

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|
| `x` | `Tensor` | ✓ | `` | 3-D [N,C,L] tensor (NCL) |
| `kernel_size` | `PoolLen` | ✓ | `` | pool window (int or {L}) |
| `stride` | `PoolLen` |  | `` | stride (default kernel_size) |
| `padding` | `PoolPad` |  | `0` | 'SAME'/'VALID' / int / {L} / 2-list / pair-list |
| `return_mask` | `boolean` |  | `false` | also return max indices (1-based, C4) |
| `ceil_mode` | `boolean` |  | `false` | ceil output shape (pooling.py:637) |
| `dilation` | `PoolLen` |  | `1` | dilation (pooling.py:638) |

## paddle.avg_pool2d

`paddle.avg_pool2d( x, kernel_size, [stride], [padding], [ceil_mode], [exclusive], [divisor_override], [data_format] )`

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|
| `x` | `Tensor` | ✓ | `` | 4-D [N,C,H,W] tensor |
| `kernel_size` | `PoolLen` | ✓ | `` | pool window (int or {H,W}) |
| `stride` | `PoolLen` |  | `` | stride (default kernel_size) |
| `padding` | `PoolPad` |  | `0` | 'SAME'/'VALID' / int / {H,W} / 4-list / pair-list |
| `ceil_mode` | `boolean` |  | `false` | ceil output shape (pooling.py:332) |
| `exclusive` | `boolean` |  | `true` | exclude padding in avg (pooling.py:333) |
| `divisor_override` | `number` |  | `` | override division factor (pooling.py:407-411) |
| `data_format` | `string` |  | `"NCHW"` | 'NCHW' or 'NHWC' (pooling.py:335) |

## paddle.max_pool2d

`paddle.max_pool2d( x, kernel_size, [stride], [padding], [return_mask], [ceil_mode], [dilation], [data_format] )`

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|
| `x` | `Tensor` | ✓ | `` | 4-D [N,C,H,W] tensor |
| `kernel_size` | `PoolLen` | ✓ | `` | pool window (int or {H,W}) |
| `stride` | `PoolLen` |  | `` | stride (default kernel_size) |
| `padding` | `PoolPad` |  | `0` | 'SAME'/'VALID' / int / {H,W} / 4-list / pair-list |
| `return_mask` | `boolean` |  | `false` | also return max indices (1-based, C4);NCHW only |
| `ceil_mode` | `boolean` |  | `false` | ceil output shape (pooling.py:1187) |
| `dilation` | `PoolLen` |  | `1` | dilation (pooling.py:1188) |
| `data_format` | `string` |  | `"NCHW"` | 'NCHW' or 'NHWC' (pooling.py:1189) |

## paddle.avg_pool3d

`paddle.avg_pool3d( x, kernel_size, [stride], [padding], [ceil_mode], [exclusive], [divisor_override], [data_format] )`

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|
| `x` | `Tensor` | ✓ | `` | 5-D [N,C,D,H,W] tensor |
| `kernel_size` | `PoolLen` | ✓ | `` | pool window (int or {D,H,W}) |
| `stride` | `PoolLen` |  | `` | stride (default kernel_size) |
| `padding` | `PoolPad` |  | `0` | 'SAME'/'VALID' / int / {D,H,W} / 6-list / pair-list |
| `ceil_mode` | `boolean` |  | `false` | ceil output shape (pooling.py:462) |
| `exclusive` | `boolean` |  | `true` | exclude padding in avg (pooling.py:463) |
| `divisor_override` | `number` |  | `` | override division factor (pooling.py:534) |
| `data_format` | `string` |  | `"NCDHW"` | 'NCDHW' or 'NDHWC' (pooling.py:465) |

## paddle.max_pool3d

`paddle.max_pool3d( x, kernel_size, [stride], [padding], [return_mask], [ceil_mode], [dilation], [data_format] )`

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|
| `x` | `Tensor` | ✓ | `` | 5-D [N,C,D,H,W] tensor |
| `kernel_size` | `PoolLen` | ✓ | `` | pool window (int or {D,H,W}) |
| `stride` | `PoolLen` |  | `` | stride (default kernel_size) |
| `padding` | `PoolPad` |  | `0` | 'SAME'/'VALID' / int / {D,H,W} / 6-list / pair-list |
| `return_mask` | `boolean` |  | `false` | also return max indices (1-based, C4);NCDHW only |
| `ceil_mode` | `boolean` |  | `false` | ceil output shape (pooling.py:1379) |
| `dilation` | `PoolLen` |  | `1` | dilation (pooling.py:1380) |
| `data_format` | `string` |  | `"NCDHW"` | 'NCDHW' or 'NDHWC' (pooling.py:1381) |

## paddle.adaptive_avg_pool1d

`paddle.adaptive_avg_pool1d( x, output_size )`

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|
| `x` | `Tensor` | ✓ | `` | 3-D [N,C,L] tensor (NCL) |
| `output_size` | `PoolLen` | ✓ | `` | target L (int or {L}) |

## paddle.adaptive_avg_pool2d

`paddle.adaptive_avg_pool2d( x, output_size, [data_format] )`

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|
| `x` | `Tensor` | ✓ | `` | 4-D [N,C,H,W] tensor |
| `output_size` | `PoolLen` | ✓ | `` | target {H,W} (int = both) |
| `data_format` | `string` |  | `"NCHW"` | 'NCHW' or 'NHWC' (pooling.py:1643) |

## paddle.adaptive_avg_pool3d

`paddle.adaptive_avg_pool3d( x, output_size, [data_format] )`

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|
| `x` | `Tensor` | ✓ | `` | 5-D [N,C,D,H,W] tensor |
| `output_size` | `PoolLen` | ✓ | `` | target {D,H,W} (int = all) |
| `data_format` | `string` |  | `"NCDHW"` | 'NCDHW' or 'NDHWC' (pooling.py:1776) |

## paddle.adaptive_max_pool1d

`paddle.adaptive_max_pool1d( x, output_size, [return_mask] )`

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|
| `x` | `Tensor` | ✓ | `` | 3-D [N,C,L] tensor (NCL) |
| `output_size` | `PoolLen` | ✓ | `` | target L (int or {L}) |
| `return_mask` | `boolean` |  | `false` | also return max indices (1-based, C4) |

## paddle.adaptive_max_pool2d

`paddle.adaptive_max_pool2d( x, output_size, [return_mask] )`

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|
| `x` | `Tensor` | ✓ | `` | 4-D [N,C,H,W] tensor |
| `output_size` | `PoolLen` | ✓ | `` | target {H,W} (int = both) |
| `return_mask` | `boolean` |  | `false` | also return max indices (1-based, C4) |

## paddle.adaptive_max_pool3d

`paddle.adaptive_max_pool3d( x, output_size, [return_mask] )`

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|
| `x` | `Tensor` | ✓ | `` | 5-D [N,C,D,H,W] tensor |
| `output_size` | `PoolLen` | ✓ | `` | target {D,H,W} (int = all) |
| `return_mask` | `boolean` |  | `false` | also return max indices (1-based, C4) |

## paddle.dropout

`paddle.dropout( x, [p], [axis], [training], [inplace], [mode] )`

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|
| `x` | `Tensor` | ✓ | `` | input (fp16/fp32/fp64) |
| `p` | `number` |  | `0.5` | zero-out probability (common.py:1235) |
| `axis` | `any` |  | `` | dropout_nd axes; nil = element-wise (v2) |
| `training` | `boolean` |  | `true` | train phase; is_test = not training (common.py:1427) |
| `inplace` | `boolean` |  | `false` | in-place variant (generator M2) |
| `mode` | `string` |  | `"upscale_in_train"` | 'upscale_in_train' \| 'downscale_in_infer' (common.py:1238) |

## paddle.batch_norm

`paddle.batch_norm( x, running_mean, running_var, [weight], [bias], [training], [momentum], [epsilon], [data_format], [use_global_stats] )`

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|
| `x` | `Tensor` | ✓ | `` | input [N,C,...] (float32/64) |
| `running_mean` | `Tensor` | ✓ | `` | running mean (1-D, C) |
| `running_var` | `Tensor` | ✓ | `` | running variance (1-D, C) |
| `weight` | `Tensor` |  | `` | scale gamma (1-D, C); nil = identity |
| `bias` | `Tensor` |  | `` | shift beta (1-D, C); nil = zero |
| `training` | `boolean` |  | `false` | train mode; is_test = not training (norm.py:258) |
| `momentum` | `number` |  | `0.9` | running stats momentum (norm.py:256) |
| `epsilon` | `number` |  | `1e-5` | variance epsilon (norm.py:257) |
| `data_format` | `string` |  | `"NCHW"` | 'NC'/'NCL'/'NCHW'/'NCDHW' -> NCHW; 'NLC'/'NHWC'/'NDHWC' -> NHWC |
| `use_global_stats` | `boolean` |  | `` | nil: is_test by training (norm.py:246) |

## paddle.layer_norm

`paddle.layer_norm( x, normalized_shape, [weight], [bias], [epsilon] )`

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|
| `x` | `Tensor` | ✓ | `` | input tensor (bf16/f16/f32/f64) |
| `normalized_shape` | `Union { number,
    table }` | ✓ | `` | 1-based 轴范围闭区间 {start,end} 或单轴 int(归一化到末尾) |
| `weight` | `Tensor` |  | `` | per-element gain (norm.py:356); nil = identity |
| `bias` | `Tensor` |  | `` | per-element shift (norm.py:357); nil = zero |
| `epsilon` | `number` |  | `1e-5` | variance epsilon (norm.py:358) |

## paddle.mse_loss

`paddle.mse_loss( input, label, [reduction] )`

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|
| `input` | `Tensor` | ✓ | `` | prediction (float32/64) |
| `label` | `Tensor` | ✓ | `` | target, same shape |
| `reduction` | `string` |  | `"mean"` | 'none' \| 'mean' \| 'sum' (loss.py:2046) |

## paddle.l1_loss

`paddle.l1_loss( input, label, [reduction] )`

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|
| `input` | `Tensor` | ✓ | `` | prediction (float32/64/int) |
| `label` | `Tensor` | ✓ | `` | target, same shape |
| `reduction` | `string` |  | `"mean"` | 'none' \| 'mean' \| 'sum' (loss.py:1508) |

## paddle.smooth_l1_loss

`paddle.smooth_l1_loss( input, label, [reduction], [delta], [is_huber] )`

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|
| `input` | `Tensor` | ✓ | `` | prediction (float32/64) |
| `label` | `Tensor` | ✓ | `` | target, same shape |
| `reduction` | `string` |  | `"mean"` | 'none' \| 'mean' \| 'sum' (loss.py:1251) |
| `delta` | `number` |  | `1.0` | huber threshold (loss.py:1186) |
| `is_huber` | `boolean` |  | `true` | False divides loss by delta (loss.py:1200) |

## paddle.binary_cross_entropy

`paddle.binary_cross_entropy( input, label, [weight], [reduction] )`

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|
| `input` | `Tensor` | ✓ | `` | probabilities (sigmoid output), in [0,1] |
| `label` | `Tensor` | ✓ | `` | target, same shape, in [0,1] |
| `weight` | `Tensor` |  | `` | per-element rescale (loss.py:646); nil = none |
| `reduction` | `string` |  | `"mean"` | 'none' \| 'mean' \| 'sum' (loss.py:651) |

## paddle.binary_cross_entropy_with_logits

`paddle.binary_cross_entropy_with_logits( logit, label, [weight], [reduction], [pos_weight] )`

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|
| `logit` | `Tensor` | ✓ | `` | raw logits (pre-sigmoid) |
| `label` | `Tensor` | ✓ | `` | target, same shape, in [0,1] |
| `weight` | `Tensor` |  | `` | per-element rescale (loss.py:819); nil = none |
| `reduction` | `string` |  | `"mean"` | 'none' \| 'mean' \| 'sum' (loss.py:824) |
| `pos_weight` | `Tensor` |  | `` | positive-class weight (loss.py:821); nil = none |

## paddle.cross_entropy

`paddle.cross_entropy( input, label, [weight], [ignore_index], [reduction], [soft_label], [axis], [use_softmax], [label_smoothing] )`

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|
| `input` | `Tensor` | ✓ | `` | logits [N..., C] (fp32/64) |
| `label` | `Tensor` | ✓ | `` | class ids, 1-based (C4) |
| `weight` | `Tensor` |  | `` | class weights (v2, tasks 剩余) |
| `ignore_index` | `number` |  | `-100` | class id to ignore, 1-based (C4, nn.md sec.3) |
| `reduction` | `string` |  | `"mean"` | 'none' \| 'mean' \| 'sum' (loss.py:2965) |
| `soft_label` | `boolean` |  | `false` | one-hot target (v2, tasks 剩余) |
| `axis` | `number` |  | `-1` | class axis, 1-based (C4) |
| `use_softmax` | `boolean` |  | `true` | softmax inside op (loss.py:2910) |
| `label_smoothing` | `number` |  | `0.0` | smoothing epsilon (v2, tasks 剩余) |

