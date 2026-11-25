# paddle.nn

> 由 `tools/gen/gen_api_docs.lua` 自动生成。**不要手改**。

| API | 签名 |
|---|---|
| [paddle.Softplus](Softplus.html) | `Softplus{  }` |
| [paddle.SELU](SELU.html) | `SELU{  }` |
| [paddle.Hardtanh](Hardtanh.html) | `Hardtanh{  }` |
| [paddle.Tanhshrink](Tanhshrink.html) | `Tanhshrink{  }` |
| [paddle.ELU](ELU.html) | `ELU{  }` |
| [paddle.Sigmoid](Sigmoid.html) | `Sigmoid{  }` |
| [paddle.RReLU](RReLU.html) | `RReLU{  }` |
| [paddle.Softmax](Softmax.html) | `Softmax{ axis, name }` |
| [paddle.LogSigmoid](LogSigmoid.html) | `LogSigmoid{  }` |
| [paddle.Maxout](Maxout.html) | `Maxout{  }` |
| [paddle.ReLU](ReLU.html) | `ReLU{  }` |
| [paddle.Softmax2D](Softmax2D.html) | `Softmax2D{  }` |
| [paddle.Hardswish](Hardswish.html) | `Hardswish{  }` |
| [paddle.Tanh](Tanh.html) | `Tanh{  }` |
| [paddle.CELU](CELU.html) | `CELU{  }` |
| [paddle.Mish](Mish.html) | `Mish{  }` |
| [paddle.Hardshrink](Hardshrink.html) | `Hardshrink{  }` |
| [paddle.Silu](Silu.html) | `Silu{  }` |
| [paddle.GELU](GELU.html) | `GELU{  }` |
| [paddle.Swish](Swish.html) | `Swish{  }` |
| [paddle.LeakyReLU](LeakyReLU.html) | `LeakyReLU{  }` |
| [paddle.Softshrink](Softshrink.html) | `Softshrink{  }` |
| [paddle.LogSoftmax](LogSoftmax.html) | `LogSoftmax{ axis, name }` |
| [paddle.PReLU](PReLU.html) | `PReLU{ num_parameters, init, weight_attr, data_format, name }` |
| [paddle.Softsign](Softsign.html) | `Softsign{  }` |
| [paddle.ReLU6](ReLU6.html) | `ReLU6{  }` |
| [paddle.ThresholdedReLU](ThresholdedReLU.html) | `ThresholdedReLU{  }` |
| [paddle.Hardsigmoid](Hardsigmoid.html) | `Hardsigmoid{  }` |
| [paddle.Flatten](Flatten.html) | `Flatten{ start_axis, stop_axis }` |
| [paddle.Dropout3D](Dropout3D.html) | `Dropout3D{ p, data_format, name }` |
| [paddle.Dropout](Dropout.html) | `Dropout{ p, axis, mode, inplace, name }` |
| [paddle.Dropout2D](Dropout2D.html) | `Dropout2D{ p, data_format, name }` |
| [paddle.Embedding](Embedding.html) | `Embedding{ num_embeddings, embedding_dim, padding_idx, sparse, weight_attr, name }` |
| [paddle.Conv2D](Conv2D.html) | `Conv2D{ in_channels, out_channels, kernel_size, stride, padding, dilation, groups, padding_mode, weight_attr, bias_attr, data_format, output_padding, bias, name }` |
| [paddle.Conv2DTranspose](Conv2DTranspose.html) | `Conv2DTranspose{ in_channels, out_channels, kernel_size, stride, padding, dilation, groups, padding_mode, weight_attr, bias_attr, data_format, output_padding, bias, name }` |
| [paddle.Conv3D](Conv3D.html) | `Conv3D{ in_channels, out_channels, kernel_size, stride, padding, dilation, groups, padding_mode, weight_attr, bias_attr, data_format, output_padding, bias, name }` |
| [paddle.Conv3DTranspose](Conv3DTranspose.html) | `Conv3DTranspose{ in_channels, out_channels, kernel_size, stride, padding, dilation, groups, padding_mode, weight_attr, bias_attr, data_format, output_padding, bias, name }` |
| [paddle.Conv1DTranspose](Conv1DTranspose.html) | `Conv1DTranspose{ in_channels, out_channels, kernel_size, stride, padding, dilation, groups, padding_mode, weight_attr, bias_attr, data_format, output_padding, bias, name }` |
| [paddle.Conv1D](Conv1D.html) | `Conv1D{ in_channels, out_channels, kernel_size, stride, padding, dilation, groups, padding_mode, weight_attr, bias_attr, data_format, output_padding, bias, name }` |
| [paddle.Linear](Linear.html) | `Linear{ in_features, out_features, weight_attr, bias_attr, name }` |
| [paddle.BCEWithLogitsLoss](BCEWithLogitsLoss.html) | `BCEWithLogitsLoss{ weight, reduction, pos_weight, name }` |
| [paddle.BCELoss](BCELoss.html) | `BCELoss{ weight, reduction, name }` |
| [paddle.L1Loss](L1Loss.html) | `L1Loss{ reduction }` |
| [paddle.MSELoss](MSELoss.html) | `MSELoss{ reduction }` |
| [paddle.SmoothL1Loss](SmoothL1Loss.html) | `SmoothL1Loss{ reduction, delta, is_huber }` |
| [paddle.CrossEntropyLoss](CrossEntropyLoss.html) | `CrossEntropyLoss{ weight, ignore_index, reduction, soft_label, axis, use_softmax, label_smoothing }` |
| [paddle.GroupNorm](GroupNorm.html) | `GroupNorm{ num_groups, num_channels, epsilon, affine, weight_attr, bias_attr, data_format, name }` |
| [paddle.LayerNorm](LayerNorm.html) | `LayerNorm{ normalized_shape, epsilon, elementwise_affine, bias, weight_attr, bias_attr, name }` |
| [paddle.MaxPool3D](MaxPool3D.html) | `MaxPool3D{ kernel_size, stride, padding, return_mask, ceil_mode, dilation, data_format, name }` |
| [paddle.AdaptiveAvgPool1D](AdaptiveAvgPool1D.html) | `AdaptiveAvgPool1D{ output_size, name }` |
| [paddle.AdaptiveMaxPool1D](AdaptiveMaxPool1D.html) | `AdaptiveMaxPool1D{ output_size, return_mask, name }` |
| [paddle.AvgPool1D](AvgPool1D.html) | `AvgPool1D{ kernel_size, stride, padding, exclusive, ceil_mode, name }` |
| [paddle.MaxPool2D](MaxPool2D.html) | `MaxPool2D{ kernel_size, stride, padding, return_mask, ceil_mode, dilation, data_format, name }` |
| [paddle.AvgPool3D](AvgPool3D.html) | `AvgPool3D{ kernel_size, stride, padding, ceil_mode, exclusive, divisor_override, data_format, name }` |
| [paddle.AvgPool2D](AvgPool2D.html) | `AvgPool2D{ kernel_size, stride, padding, ceil_mode, exclusive, divisor_override, data_format, name }` |
| [paddle.AdaptiveAvgPool2D](AdaptiveAvgPool2D.html) | `AdaptiveAvgPool2D{ output_size, data_format, name }` |
| [paddle.AdaptiveMaxPool2D](AdaptiveMaxPool2D.html) | `AdaptiveMaxPool2D{ output_size, return_mask, name }` |
| [paddle.AdaptiveAvgPool3D](AdaptiveAvgPool3D.html) | `AdaptiveAvgPool3D{ output_size, data_format, name }` |
| [paddle.AdaptiveMaxPool3D](AdaptiveMaxPool3D.html) | `AdaptiveMaxPool3D{ output_size, return_mask, name }` |
| [paddle.MaxPool1D](MaxPool1D.html) | `MaxPool1D{ kernel_size, stride, padding, return_mask, ceil_mode, dilation, name }` |

