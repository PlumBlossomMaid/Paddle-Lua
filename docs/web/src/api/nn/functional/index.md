# paddle.nn.functional

> 由 `tools/gen/gen_api_docs.lua` 自动生成。**不要手改**。

| API | 签名 |
|---|---|
| [paddle.nn.functional.relu](relu.html) | `relu( x, inplace )` |
| [paddle.nn.functional.leaky_relu](leaky_relu.html) | `leaky_relu( x, negative_slope, inplace )` |
| [paddle.nn.functional.silu](silu.html) | `silu( x, inplace )` |
| [paddle.nn.functional.sigmoid](sigmoid.html) | `sigmoid( x )` |
| [paddle.nn.functional.tanh](tanh.html) | `tanh( x )` |
| [paddle.nn.functional.gelu](gelu.html) | `gelu( x, approximate )` |
| [paddle.nn.functional.softmax](softmax.html) | `softmax( x, axis )` |
| [paddle.nn.functional.log_softmax](log_softmax.html) | `log_softmax( x, axis )` |
| [paddle.nn.functional.softplus](softplus.html) | `softplus( x, beta, threshold )` |
| [paddle.nn.functional.hardswish](hardswish.html) | `hardswish( x, inplace )` |
| [paddle.nn.functional.elu](elu.html) | `elu( x, alpha, inplace )` |
| [paddle.nn.functional.celu](celu.html) | `celu( x, alpha, inplace )` |
| [paddle.nn.functional.relu6](relu6.html) | `relu6( x, inplace )` |
| [paddle.nn.functional.hardtanh](hardtanh.html) | `hardtanh( x, min, max )` |
| [paddle.nn.functional.hardsigmoid](hardsigmoid.html) | `hardsigmoid( x, slope, offset, inplace )` |
| [paddle.nn.functional.thresholded_relu](thresholded_relu.html) | `thresholded_relu( x, threshold, value )` |
| [paddle.nn.functional.selu](selu.html) | `selu( x, scale, alpha, inplace )` |
| [paddle.nn.functional.softsign](softsign.html) | `softsign( x )` |
| [paddle.nn.functional.tanhshrink](tanhshrink.html) | `tanhshrink( x )` |
| [paddle.nn.functional.swish](swish.html) | `swish( x, inplace )` |
| [paddle.nn.functional.log_sigmoid](log_sigmoid.html) | `log_sigmoid( x )` |
| [paddle.nn.functional.mish](mish.html) | `mish( x, inplace )` |
| [paddle.nn.functional.softshrink](softshrink.html) | `softshrink( x, threshold )` |
| [paddle.nn.functional.hardshrink](hardshrink.html) | `hardshrink( x, threshold )` |
| [paddle.nn.functional.maxout](maxout.html) | `maxout( x, groups, axis )` |
| [paddle.nn.functional.prelu](prelu.html) | `prelu( x, weight, data_format )` |
| [paddle.nn.functional.rrelu](rrelu.html) | `rrelu( x, lower, upper, training, inplace )` |
| [paddle.nn.functional.gumbel_softmax](gumbel_softmax.html) | `gumbel_softmax( x, temperature, hard, axis )` |
| [paddle.nn.functional.avg_pool1d](avg_pool1d.html) | `avg_pool1d( x, kernel_size, stride, padding, exclusive, ceil_mode )` |
| [paddle.nn.functional.max_pool1d](max_pool1d.html) | `max_pool1d( x, kernel_size, stride, padding, return_mask, ceil_mode, dilation )` |
| [paddle.nn.functional.avg_pool2d](avg_pool2d.html) | `avg_pool2d( x, kernel_size, stride, padding, ceil_mode, exclusive, divisor_override, data_format )` |
| [paddle.nn.functional.max_pool2d](max_pool2d.html) | `max_pool2d( x, kernel_size, stride, padding, return_mask, ceil_mode, dilation, data_format )` |
| [paddle.nn.functional.avg_pool3d](avg_pool3d.html) | `avg_pool3d( x, kernel_size, stride, padding, ceil_mode, exclusive, divisor_override, data_format )` |
| [paddle.nn.functional.max_pool3d](max_pool3d.html) | `max_pool3d( x, kernel_size, stride, padding, return_mask, ceil_mode, dilation, data_format )` |
| [paddle.nn.functional.adaptive_avg_pool1d](adaptive_avg_pool1d.html) | `adaptive_avg_pool1d( x, output_size )` |
| [paddle.nn.functional.adaptive_avg_pool2d](adaptive_avg_pool2d.html) | `adaptive_avg_pool2d( x, output_size, data_format )` |
| [paddle.nn.functional.adaptive_avg_pool3d](adaptive_avg_pool3d.html) | `adaptive_avg_pool3d( x, output_size, data_format )` |
| [paddle.nn.functional.adaptive_max_pool1d](adaptive_max_pool1d.html) | `adaptive_max_pool1d( x, output_size, return_mask )` |
| [paddle.nn.functional.adaptive_max_pool2d](adaptive_max_pool2d.html) | `adaptive_max_pool2d( x, output_size, return_mask )` |
| [paddle.nn.functional.adaptive_max_pool3d](adaptive_max_pool3d.html) | `adaptive_max_pool3d( x, output_size, return_mask )` |
| [paddle.nn.functional.dropout](dropout.html) | `dropout( x, p, axis, training, inplace, mode )` |
| [paddle.nn.functional.batch_norm](batch_norm.html) | `batch_norm( x, running_mean, running_var, weight, bias, training, momentum, epsilon, data_format, use_global_stats )` |
| [paddle.nn.functional.layer_norm](layer_norm.html) | `layer_norm( x, normalized_shape, weight, bias, epsilon )` |
| [paddle.nn.functional.mse_loss](mse_loss.html) | `mse_loss( input, label, reduction )` |
| [paddle.nn.functional.l1_loss](l1_loss.html) | `l1_loss( input, label, reduction )` |
| [paddle.nn.functional.smooth_l1_loss](smooth_l1_loss.html) | `smooth_l1_loss( input, label, reduction, delta, is_huber )` |
| [paddle.nn.functional.binary_cross_entropy](binary_cross_entropy.html) | `binary_cross_entropy( input, label, weight, reduction )` |
| [paddle.nn.functional.binary_cross_entropy_with_logits](binary_cross_entropy_with_logits.html) | `binary_cross_entropy_with_logits( logit, label, weight, reduction, pos_weight )` |
| [paddle.nn.functional.cross_entropy](cross_entropy.html) | `cross_entropy( input, label, weight, ignore_index, reduction, soft_label, axis, use_softmax, label_smoothing )` |
| [paddle.nn.functional.conv2d](conv2d.html) | `conv2d( x, weight, bias, stride, padding, dilation, groups, data_format )` |
| [paddle.nn.functional.pad](pad.html) | `pad( x, pad, mode, value, data_format )` |

