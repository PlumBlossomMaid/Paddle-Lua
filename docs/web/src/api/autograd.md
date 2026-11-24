# paddle.autograd

自动微分:`paddle.autograd` 提供 `backward` / `grad` 与梯度开关。

## 函数

| 函数 | 说明 |
|---|---|
| `paddle.autograd.backward{ tensors, [grad_tensors], [retain_graph] }` | 反向传播;`tensors` 是 Tensor 或 Tensor 列表 |
| `paddle.autograd.grad{ outputs, inputs, [grad_outputs], [retain_graph], [create_graph], [only_inputs], [allow_unused] }` | 计算并返回梯度列表 |
| `paddle.autograd.no_grad(fn)` | 在 `fn` 内关闭梯度追踪,返回 `fn` 的返回值 |
| `paddle.autograd.enable_grad(fn)` | 在 `fn` 内开启梯度追踪 |
| `paddle.autograd.set_grad_enabled(mode)` | 全局开关梯度追踪 |
| `paddle.autograd.is_grad_enabled()` | 当前是否在追踪梯度 |

## 示例

```lua
local paddle = require "paddle"

local x = paddle.randn{3}
x:set_stop_gradient(false)

local y = x * x
paddle.autograd.backward{ tensors = y }
print(x:grad())          -- 2x
```

```lua
-- no_grad:推理/数据预处理时关梯度,省显存
local loss = paddle.autograd.no_grad(function()
  return model:forward(x)
end)
```

## 语义要点

- 与 Python Paddle 同名同默认(`retain_graph = false`、`create_graph = false`、
  `only_inputs = true`、`allow_unused = false`)
- `backward` 遇到 "graph already freed" 类错误时会提示
  `retain_graph = true` 用法(显存紧张时图会被提前释放)
- `Tensor` 侧的等价入口:`x:backward()`、`paddle.autograd.backward{x}`
