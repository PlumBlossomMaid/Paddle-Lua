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
paddle.autograd.set_grad_enabled(true)   -- 开启建图

local y = net(x)                         -- 前向(建 autograd 图)
paddle.autograd.backward{ tensors = y }  -- 反向传播

local grads = paddle.autograd.grad{      -- 或:显式取梯度
  outputs = y, inputs = params,
}
```

```lua
-- no_grad:推理 / 数据预处理时关梯度,省显存
local loss = paddle.autograd.no_grad(function()
  return model:forward(x)
end)

-- Tensor 侧等价入口
x:backward()                    -- 等价 backward{ tensors = { x } }
x:backward{ retain_graph = true }
```

## 语义要点

- 与 Python Paddle 同名同默认(`retain_graph = false`、`create_graph = false`、
  `only_inputs = true`、`allow_unused = false`)
- **`grad_tensors` / `retain_graph` 永远显式传**(传 nil 会静默丢后续参数
  ——sol2 把 nil 当参数表结束符,实测坑,已在包装层规避)
- `backward` 遇到 "graph already freed" 类错误时会提示
  `retain_graph = true` 用法(显存紧张时图会被提前释放)
- 训练时初始化权重要在 **`no_grad` 之外**(否则把 gaussian 的反向节点
  挂进 autograd 图,之后 backward 到同一参数崩溃)

> 📌 逐张量的 `stop_gradient` getter/setter 在契约文档
> `docs/migration/plan/api/tensor.md` 中定义,随 P6 阶段落地;当前全局
> 开关 `set_grad_enabled` / 上下文 `no_grad` 即可覆盖训练主路径。
