# paddle.nn

> 由 `tools/gen/gen_api_docs.lua` 自动生成。**不要手改**。

| API | 签名 |
|---|---|
| [paddle.nn.Layer](Layer.html) | `Layer{ ... }` |
| [paddle.nn.Sequential](Sequential.html) | `Sequential{  }` |
| [paddle.nn.LayerList](LayerList.html) | `LayerList{  }` |
| [paddle.nn.LayerDict](LayerDict.html) | `LayerDict{  }` |
| [paddle.nn.Softplus](Softplus.html) | `Softplus{  }` |
| [paddle.nn.SELU](SELU.html) | `SELU{  }` |
| [paddle.nn.Hardtanh](Hardtanh.html) | `Hardtanh{  }` |
| [paddle.nn.Tanhshrink](Tanhshrink.html) | `Tanhshrink{  }` |
| [paddle.nn.ELU](ELU.html) | `ELU{  }` |
| [paddle.nn.Sigmoid](Sigmoid.html) | `Sigmoid{  }` |
| [paddle.nn.RReLU](RReLU.html) | `RReLU{  }` |
| [paddle.nn.Softmax](Softmax.html) | `Softmax{ axis, name }` |
| [paddle.nn.LogSigmoid](LogSigmoid.html) | `LogSigmoid{  }` |
| [paddle.nn.Maxout](Maxout.html) | `Maxout{  }` |
| [paddle.nn.ReLU](ReLU.html) | `ReLU{  }` |
| [paddle.nn.Softmax2D](Softmax2D.html) | `Softmax2D{  }` |
| [paddle.nn.Hardswish](Hardswish.html) | `Hardswish{  }` |
| [paddle.nn.Tanh](Tanh.html) | `Tanh{  }` |
| [paddle.nn.CELU](CELU.html) | `CELU{  }` |
| [paddle.nn.Mish](Mish.html) | `Mish{  }` |
| [paddle.nn.Hardshrink](Hardshrink.html) | `Hardshrink{  }` |
| [paddle.nn.Silu](Silu.html) | `Silu{  }` |
| [paddle.nn.GELU](GELU.html) | `GELU{  }` |
| [paddle.nn.Swish](Swish.html) | `Swish{  }` |
| [paddle.nn.LeakyReLU](LeakyReLU.html) | `LeakyReLU{  }` |
| [paddle.nn.Softshrink](Softshrink.html) | `Softshrink{  }` |
| [paddle.nn.LogSoftmax](LogSoftmax.html) | `LogSoftmax{ axis, name }` |
| [paddle.nn.PReLU](PReLU.html) | `PReLU{ num_parameters, init, weight_attr, data_format, name }` |
| [paddle.nn.Softsign](Softsign.html) | `Softsign{  }` |
| [paddle.nn.ReLU6](ReLU6.html) | `ReLU6{  }` |
| [paddle.nn.ThresholdedReLU](ThresholdedReLU.html) | `ThresholdedReLU{  }` |
| [paddle.nn.Hardsigmoid](Hardsigmoid.html) | `Hardsigmoid{  }` |
| [paddle.nn.Flatten](Flatten.html) | `Flatten{ start_axis, stop_axis }` |
| [paddle.nn.Dropout3D](Dropout3D.html) | `Dropout3D{ p, data_format, name }` |
| [paddle.nn.Dropout](Dropout.html) | `Dropout{ p, axis, mode, inplace, name }` |
| [paddle.nn.Dropout2D](Dropout2D.html) | `Dropout2D{ p, data_format, name }` |
| [paddle.nn.Embedding](Embedding.html) | `Embedding{ num_embeddings, embedding_dim, padding_idx, sparse, weight_attr, name }` |
| [paddle.nn.Conv2D](Conv2D.html) | `Conv2D{ in_channels, out_channels, kernel_size, stride, padding, dilation, groups, padding_mode, weight_attr, bias_attr, data_format, output_padding, bias, name }` |
| [paddle.nn.Conv2DTranspose](Conv2DTranspose.html) | `Conv2DTranspose{ in_channels, out_channels, kernel_size, stride, padding, dilation, groups, padding_mode, weight_attr, bias_attr, data_format, output_padding, bias, name }` |
| [paddle.nn.Conv3D](Conv3D.html) | `Conv3D{ in_channels, out_channels, kernel_size, stride, padding, dilation, groups, padding_mode, weight_attr, bias_attr, data_format, output_padding, bias, name }` |
| [paddle.nn.Conv3DTranspose](Conv3DTranspose.html) | `Conv3DTranspose{ in_channels, out_channels, kernel_size, stride, padding, dilation, groups, padding_mode, weight_attr, bias_attr, data_format, output_padding, bias, name }` |
| [paddle.nn.Conv1DTranspose](Conv1DTranspose.html) | `Conv1DTranspose{ in_channels, out_channels, kernel_size, stride, padding, dilation, groups, padding_mode, weight_attr, bias_attr, data_format, output_padding, bias, name }` |
| [paddle.nn.Conv1D](Conv1D.html) | `Conv1D{ in_channels, out_channels, kernel_size, stride, padding, dilation, groups, padding_mode, weight_attr, bias_attr, data_format, output_padding, bias, name }` |
| [paddle.nn.Linear](Linear.html) | `Linear{ in_features, out_features, weight_attr, bias_attr, name }` |
| [paddle.nn.BCEWithLogitsLoss](BCEWithLogitsLoss.html) | `BCEWithLogitsLoss{ weight, reduction, pos_weight, name }` |
| [paddle.nn.BCELoss](BCELoss.html) | `BCELoss{ weight, reduction, name }` |
| [paddle.nn.L1Loss](L1Loss.html) | `L1Loss{ reduction }` |
| [paddle.nn.MSELoss](MSELoss.html) | `MSELoss{ reduction }` |
| [paddle.nn.SmoothL1Loss](SmoothL1Loss.html) | `SmoothL1Loss{ reduction, delta, is_huber }` |
| [paddle.nn.CrossEntropyLoss](CrossEntropyLoss.html) | `CrossEntropyLoss{ weight, ignore_index, reduction, soft_label, axis, use_softmax, label_smoothing }` |
| [paddle.nn.GroupNorm](GroupNorm.html) | `GroupNorm{ num_groups, num_channels, epsilon, affine, weight_attr, bias_attr, data_format, name }` |
| [paddle.nn.LayerNorm](LayerNorm.html) | `LayerNorm{ normalized_shape, epsilon, elementwise_affine, bias, weight_attr, bias_attr, name }` |
| [paddle.nn.MaxPool3D](MaxPool3D.html) | `MaxPool3D{ kernel_size, stride, padding, return_mask, ceil_mode, dilation, data_format, name }` |
| [paddle.nn.AdaptiveAvgPool1D](AdaptiveAvgPool1D.html) | `AdaptiveAvgPool1D{ output_size, name }` |
| [paddle.nn.AdaptiveMaxPool1D](AdaptiveMaxPool1D.html) | `AdaptiveMaxPool1D{ output_size, return_mask, name }` |
| [paddle.nn.AvgPool1D](AvgPool1D.html) | `AvgPool1D{ kernel_size, stride, padding, exclusive, ceil_mode, name }` |
| [paddle.nn.MaxPool2D](MaxPool2D.html) | `MaxPool2D{ kernel_size, stride, padding, return_mask, ceil_mode, dilation, data_format, name }` |
| [paddle.nn.AvgPool3D](AvgPool3D.html) | `AvgPool3D{ kernel_size, stride, padding, ceil_mode, exclusive, divisor_override, data_format, name }` |
| [paddle.nn.AvgPool2D](AvgPool2D.html) | `AvgPool2D{ kernel_size, stride, padding, ceil_mode, exclusive, divisor_override, data_format, name }` |
| [paddle.nn.AdaptiveAvgPool2D](AdaptiveAvgPool2D.html) | `AdaptiveAvgPool2D{ output_size, data_format, name }` |
| [paddle.nn.AdaptiveMaxPool2D](AdaptiveMaxPool2D.html) | `AdaptiveMaxPool2D{ output_size, return_mask, name }` |
| [paddle.nn.AdaptiveAvgPool3D](AdaptiveAvgPool3D.html) | `AdaptiveAvgPool3D{ output_size, data_format, name }` |
| [paddle.nn.AdaptiveMaxPool3D](AdaptiveMaxPool3D.html) | `AdaptiveMaxPool3D{ output_size, return_mask, name }` |
| [paddle.nn.MaxPool1D](MaxPool1D.html) | `MaxPool1D{ kernel_size, stride, padding, return_mask, ceil_mode, dilation, name }` |

