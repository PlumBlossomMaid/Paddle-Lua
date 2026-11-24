# paddle.vision.models

> 由 `tools/gen/gen_api_docs.lua` 从 `lua/paddle/vision/models/resnet.lua` 的 argrule schema 自动生成。**不要手改** —— 改 API 请改源码再重跑生成器。

## BasicBlock{ ... }

`BasicBlock( inplanes, planes, [stride], [downsample], [groups], [base_width], [dilation] )`

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|
| `inplanes` | `number` | ✓ | `` |  |
| `planes` | `number` | ✓ | `` |  |
| `stride` | `number` |  | `1` |  |
| `downsample` | `any` |  | `` | nn.Layer or nil (resnet.py:128) |
| `groups` | `number` |  | `1` |  |
| `base_width` | `number` |  | `64` |  |
| `dilation` | `number` |  | `1` |  |

## BottleneckBlock{ ... }

`BottleneckBlock( inplanes, planes, [stride], [downsample], [groups], [base_width], [dilation] )`

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|
| `inplanes` | `number` | ✓ | `` |  |
| `planes` | `number` | ✓ | `` |  |
| `stride` | `number` |  | `1` |  |
| `downsample` | `any` |  | `` |  |
| `groups` | `number` |  | `1` |  |
| `base_width` | `number` |  | `64` |  |
| `dilation` | `number` |  | `1` |  |

## ResNet{ ... }

`ResNet( Block, [depth], [width], [num_classes], [with_pool], [groups] )`

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|
| `Block` | `table` | ✓ | `` | BasicBlock or BottleneckBlock class |
| `depth` | `number` |  | `50` |  |
| `width` | `number` |  | `64` |  |
| `num_classes` | `number` |  | `1000` |  |
| `with_pool` | `boolean` |  | `true` |  |
| `groups` | `number` |  | `1` |  |

## paddle.resnet18

`paddle.resnet18( [pretrained], [num_classes], [width], [with_pool], [groups] )`

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|
| `pretrained` | `boolean` |  | `false` |  |
| `num_classes` | `number` |  | `1000` |  |
| `width` | `number` |  | `64` |  |
| `with_pool` | `boolean` |  | `true` |  |
| `groups` | `number` |  | `1` |  |

## paddle.resnet34

`paddle.resnet34( [pretrained], [num_classes], [width], [with_pool], [groups] )`

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|
| `pretrained` | `boolean` |  | `false` |  |
| `num_classes` | `number` |  | `1000` |  |
| `width` | `number` |  | `64` |  |
| `with_pool` | `boolean` |  | `true` |  |
| `groups` | `number` |  | `1` |  |

## paddle.resnet50

`paddle.resnet50( [pretrained], [num_classes], [width], [with_pool], [groups] )`

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|
| `pretrained` | `boolean` |  | `false` |  |
| `num_classes` | `number` |  | `1000` |  |
| `width` | `number` |  | `64` |  |
| `with_pool` | `boolean` |  | `true` |  |
| `groups` | `number` |  | `1` |  |

