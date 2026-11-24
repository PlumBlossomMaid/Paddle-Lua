# paddle.nn

神经网络层:所有层继承自 `paddle.nn.Layer` 基类,容器提供组合能力。

## Layer 基类

| 方法 | 说明 |
|---|---|
| `layer:forward(x)` | 前向(子类必须覆盖) |
| `layer:train()` / `layer:eval()` | 训练/评估模式 |
| `layer:apply(fn)` | 对每个子层/参数应用 `fn` |
| `layer:parameters()` / `layer:named_parameters(prefix)` | 参数(迭代器/带名) |
| `layer:buffers()` / `layer:named_buffers(prefix)` | buffer |
| `layer:sublayers()` / `layer:named_sublayers(prefix)` | 子层 |
| `layer:state_dict()` / `layer:set_state_dict(d)` | 权重的存/取 |
| `layer:full_name()` | 含路径的层名 |
| `layer:add_sublayer(name, layer)` | 登记子层(自动注册参数) |
| `layer:create_parameter(shape, dtype, ...)` | 建参数 |
| `layer:to(place)` / `layer:cpu()` | 迁移设备 |

## 容器

| 容器 | 说明 |
|---|---|
| `nn.Sequential{ l1, l2, ... }` | 顺序执行;`#seq` 取长度、`seq:iter()` 遍历 |
| `nn.LayerList{ l1, l2, ... }` | 层列表(继承 Layer);`ml:len()` / `ml:iter()`(**不要** `ipairs`,见下) |
| `nn.LayerDict{ name = layer, ... }` | 具名字典 |

> 📌 `LayerList` 继承 `Layer`(D27),因此 `ipairs(ml)` 在 Lua 5.1 上会跑空
> —— 一律用 `ml:iter()` / `ml:len()`。

## 层类一览

- [层类 · 激活](layers/activation.html) —— ReLU / Sigmoid / Tanh / GELU / Softmax 等 28 个
- [层类 · 卷积](layers/conv.html) —— Conv1D/2D/3D + Transpose 六变体
- [层类 · 池化](layers/pooling.html) —— Max/Avg 1D/2D/3D + 自适应 12 个
- [层类 · 归一化](layers/norm.html) —— BatchNorm / LayerNorm 等
- [层类 · 损失](layers/loss.html) —— CrossEntropyLoss / MSELoss 等
- [paddle.nn.Linear](layers/linear.html)
- [通用层](layers/common.html) —— Flatten / Dropout 等
- [paddle.nn.functional](functional.html) —— 函数式接口
