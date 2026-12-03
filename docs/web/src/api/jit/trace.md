# paddle.jit.trace

> 由 `tools/gen/gen_api_docs.lua` 从 `lua/paddle/jit/init.lua` 的 argrule schema 自动生成。**不要手改** —— 改 API 请改源码再重跑生成器。

`paddle.jit.trace( fn, example_inputs )`

**参数**

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|
| `fn` | `Callable` | ✓ | `` | function or nn.Layer to trace (its forward runs once) |
| `example_inputs` | `TensorOrList` | ✓ | `` | Tensor or array of Tensors fed to fn for the recording run |

## 代码示例

```lua
-- Example: paddle.jit.trace
local paddle = require "paddle"

-- record one forward pass to get a reusable static forward (inference acceleration, P8)
local fn = function(x)
  return x * x
end
local traced = paddle.jit.trace{ fn = fn, example_inputs = paddle.ones{ 2, 2 } }
local y = traced(paddle.full{ {2, 2}, 3.0 })
print(y:shape())                          -- paddle.Size([2, 2])
```

