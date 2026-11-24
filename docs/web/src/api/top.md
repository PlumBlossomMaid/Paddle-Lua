# paddle 顶层算子

> 由 `tools/gen/gen_api_docs.lua` 从 `lua/paddle/top_ops.lua` 的 argrule schema 自动生成。**不要手改** —— 改 API 请改源码再重跑生成器。

## paddle.zeros

`paddle.zeros( shape, [dtype] )`

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|
| `shape` | `list<number>` | ✓ | `` | output shape (1-based, e.g. {2,3}) |
| `dtype` | `string` |  | `` | dtype name, default float32 |

## paddle.ones

`paddle.ones( shape, [dtype] )`

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|
| `shape` | `list<number>` | ✓ | `` | output shape |
| `dtype` | `string` |  | `` | dtype name, default float32 |

## paddle.full

`paddle.full( shape, fill_value, [dtype] )`

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|
| `shape` | `list<number>` | ✓ | `` | output shape |
| `fill_value` | `number` | ✓ | `` | constant fill value |
| `dtype` | `string` |  | `` | dtype name, default float32 |

## paddle.cast

`paddle.cast( x, dtype )`

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|
| `x` | `Tensor` | ✓ | `` | input tensor |
| `dtype` | `string` | ✓ | `` | target dtype name |

## paddle.equal

`paddle.equal( x, y )`

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|
| `x` | `Tensor` | ✓ | `` | first tensor |
| `y` | `Tensor` | ✓ | `` | second tensor |

## paddle.greater_than

`paddle.greater_than( x, y )`

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|
| `x` | `Tensor` | ✓ | `` | first tensor |
| `y` | `Tensor` | ✓ | `` | second tensor |

## paddle.sum

`paddle.sum( x, [axis], [dtype], [keepdim] )`

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|
| `x` | `Tensor` | ✓ | `` | input tensor |
| `axis` | `any` |  | `` | 1-based axis or axis list; omit for full reduce |
| `dtype` | `string` |  | `` | dtype name (optional downcast) |
| `keepdim` | `boolean` |  | `false` | keep reduced dims as size-1 |

## paddle.mean

`paddle.mean( x, [axis], [keepdim] )`

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|
| `x` | `Tensor` | ✓ | `` | input tensor |
| `axis` | `any` |  | `` | 1-based axis or axis list; omit for full reduce |
| `keepdim` | `boolean` |  | `false` | keep reduced dims as size-1 |

## paddle.argmax

`paddle.argmax( x, [axis], [keepdims], [flatten], [dtype] )`

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|
| `x` | `Tensor` | ✓ | `` | input tensor |
| `axis` | `any` |  | `` | 1-based axis (omit for flatten->single index) |
| `keepdims` | `boolean` |  | `false` | keep reduced dims as size-1 |
| `flatten` | `boolean` |  | `false` | flatten then argmax (single index) |
| `dtype` | `string` |  | `` | index dtype (default int64) |

## paddle.argsort

`paddle.argsort( x, [axis], [descending], [stable] )`

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|
| `x` | `Tensor` | ✓ | `` | input tensor |
| `axis` | `any` |  | `` | 1-based axis (omit = last dim) |
| `descending` | `boolean` |  | `false` | sort descending |
| `stable` | `boolean` |  | `false` | stable sort |

## paddle.topk

`paddle.topk( x, [k], [axis], [largest], [sorted] )`

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|
| `x` | `Tensor` | ✓ | `` | input tensor |
| `k` | `number` |  | `1` | top-k count |
| `axis` | `any` |  | `` | 1-based axis (omit = last dim) |
| `largest` | `boolean` |  | `true` | largest (true) or smallest (false) |
| `sorted` | `boolean` |  | `true` | return sorted |

## paddle.stack

`paddle.stack( x, [axis] )`

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|
| `x` | `list` | ✓ | `` | 1-based list of tensors to stack |
| `axis` | `number` |  | `1` | 1-based stack axis |

## paddle.concat

`paddle.concat( x, [axis] )`

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|
| `x` | `list` | ✓ | `` | 1-based list of tensors to concatenate |
| `axis` | `number` |  | `` | 1-based concat axis (omit = first dim) |

## paddle.unsqueeze

`paddle.unsqueeze( x, [axis] )`

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|
| `x` | `Tensor` | ✓ | `` | input tensor |
| `axis` | `any` |  | `` | 1-based axis (scalar or list) to insert as size-1 |

## paddle.less_than

`paddle.less_than( x, y )`

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|
| `x` | `Tensor` | ✓ | `` | first tensor |
| `y` | `Tensor` | ✓ | `` | second tensor |

## paddle.greater_equal

`paddle.greater_equal( x, y )`

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|
| `x` | `Tensor` | ✓ | `` | first tensor |
| `y` | `Tensor` | ✓ | `` | second tensor |

## paddle.less_equal

`paddle.less_equal( x, y )`

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|
| `x` | `Tensor` | ✓ | `` | first tensor |
| `y` | `Tensor` | ✓ | `` | second tensor |

## paddle.abs

`paddle.abs( x )`

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|
| `x` | `Tensor` | ✓ | `` | input tensor |

## paddle.sqrt

`paddle.sqrt( x )`

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|
| `x` | `Tensor` | ✓ | `` | input tensor |

## paddle.square

`paddle.square( x )`

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|
| `x` | `Tensor` | ✓ | `` | input tensor |

## paddle.log

`paddle.log( x )`

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|
| `x` | `Tensor` | ✓ | `` | input tensor |

## paddle.log10

`paddle.log10( x )`

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|
| `x` | `Tensor` | ✓ | `` | input tensor |

## paddle.subtract

`paddle.subtract( x, y )`

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|
| `x` | `Tensor` | ✓ | `` | first tensor |
| `y` | `Tensor` | ✓ | `` | second tensor |

## paddle.divide

`paddle.divide( x, y )`

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|
| `x` | `Tensor` | ✓ | `` | first tensor |
| `y` | `Tensor` | ✓ | `` | second tensor |

## paddle.maximum

`paddle.maximum( x, y )`

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|
| `x` | `Tensor` | ✓ | `` | first tensor |
| `y` | `Tensor` | ✓ | `` | second tensor |

## paddle.minimum

`paddle.minimum( x, y )`

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|
| `x` | `Tensor` | ✓ | `` | first tensor |
| `y` | `Tensor` | ✓ | `` | second tensor |

## paddle.multiply

`paddle.multiply( x, y )`

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|
| `x` | `Tensor` | ✓ | `` | first tensor |
| `y` | `Tensor` | ✓ | `` | second tensor |

