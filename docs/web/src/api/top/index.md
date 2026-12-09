# paddle 顶层算子

> 由 `tools/gen/gen_api_docs.lua` 自动生成。**不要手改**。

| API | 签名 |
|---|---|
| [paddle.zeros](zeros.html) | `zeros( shape, dtype )` |
| [paddle.ones](ones.html) | `ones( shape, dtype )` |
| [paddle.full](full.html) | `full( shape, fill_value, dtype )` |
| [paddle.arange](arange.html) | `arange( start, end, step, dtype )` |
| [paddle.range](range.html) | `range( start, end, step, dtype )` |
| [paddle.linspace](linspace.html) | `linspace( start, stop, num, dtype )` |
| [paddle.logspace](logspace.html) | `logspace( start, stop, num, base, dtype )` |
| [paddle.eye](eye.html) | `eye( num_rows, num_columns, dtype )` |
| [paddle.empty](empty.html) | `empty( shape, dtype )` |
| [paddle.tril_indices](tril_indices.html) | `tril_indices( rows, cols, offset, dtype )` |
| [paddle.triu_indices](triu_indices.html) | `triu_indices( row, col, offset, dtype )` |
| [paddle.gaussian](gaussian.html) | `gaussian( shape, mean, std, seed, dtype )` |
| [paddle.randn](randn.html) | `randn( shape, dtype )` |
| [paddle.uniform](uniform.html) | `uniform( shape, dtype, min, max, seed )` |
| [paddle.rand](rand.html) | `rand( shape, dtype )` |
| [paddle.randint](randint.html) | `randint( low, high, shape, dtype )` |
| [paddle.randperm](randperm.html) | `randperm( n, dtype )` |
| [paddle.full_like](full_like.html) | `full_like( x, value, dtype )` |
| [paddle.cast](cast.html) | `cast( x, dtype )` |
| [paddle.equal](equal.html) | `equal( x, y )` |
| [paddle.greater_than](greater_than.html) | `greater_than( x, y )` |
| [paddle.sum](sum.html) | `sum( x, axis, dtype, keepdim )` |
| [paddle.mean](mean.html) | `mean( x, axis, keepdim )` |
| [paddle.add](add.html) | `add( x, y, alpha )` |
| [paddle.subtract](subtract.html) | `subtract( x, y, alpha )` |
| [paddle.matmul](matmul.html) | `matmul( x, y, transpose_x, transpose_y )` |
| [paddle.argmax](argmax.html) | `argmax( x, axis, keepdims, flatten, dtype )` |
| [paddle.argsort](argsort.html) | `argsort( x, axis, descending, stable )` |
| [paddle.topk](topk.html) | `topk( x, k, axis, largest, sorted )` |
| [paddle.stack](stack.html) | `stack( x, axis )` |
| [paddle.concat](concat.html) | `concat( x, axis )` |
| [paddle.unsqueeze](unsqueeze.html) | `unsqueeze( x, axis )` |
| [paddle.less_than](less_than.html) | `less_than( x, y )` |
| [paddle.greater_equal](greater_equal.html) | `greater_equal( x, y )` |
| [paddle.less_equal](less_equal.html) | `less_equal( x, y )` |
| [paddle.not_equal](not_equal.html) | `not_equal( x, y )` |
| [paddle.clone](clone.html) | `clone( x )` |
| [paddle.to_tensor](to_tensor.html) | `to_tensor( data, dtype, place, stop_gradient )` |
| [paddle.abs](abs.html) | `abs( x )` |
| [paddle.sqrt](sqrt.html) | `sqrt( x )` |
| [paddle.square](square.html) | `square( x )` |
| [paddle.log](log.html) | `log( x )` |
| [paddle.log10](log10.html) | `log10( x )` |
| [paddle.zeros_like](zeros_like.html) | `zeros_like( x, dtype )` |
| [paddle.ones_like](ones_like.html) | `ones_like( x, dtype )` |
| [paddle.empty_like](empty_like.html) | `empty_like( x, dtype )` |
| [paddle.divide](divide.html) | `divide( x, y )` |
| [paddle.maximum](maximum.html) | `maximum( x, y )` |
| [paddle.minimum](minimum.html) | `minimum( x, y )` |
| [paddle.multiply](multiply.html) | `multiply( x, y )` |

