# paddle.jit.trace

> 由 `tools/gen/gen_api_docs.lua` 从 `lua/paddle/jit/init.lua` 的 argrule schema 自动生成。**不要手改** —— 改 API 请改源码再重跑生成器。

`paddle.jit.trace( fn, example_inputs )`

**参数**

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|
| `fn` | `Callable` | ✓ | `` | function or nn.Layer to trace (its forward runs once) |
| `example_inputs` | `TensorOrList` | ✓ | `` | Tensor or array of Tensors fed to fn for the recording run |

