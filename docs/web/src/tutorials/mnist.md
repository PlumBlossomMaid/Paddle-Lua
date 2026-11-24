# MNIST 手写数字识别

> 判据:2 epoch,测试集准确率 > 95%(实测 98.69%)。
> 完整可运行脚本:仓库 `examples/mnist.lua`。

## 组网

`paddle.nn.Sequential` 容器 + 表调用构造(一张参数表):

```lua
local paddle = require "paddle"
local nn = paddle.nn

local net = nn.Sequential{
  nn.Conv2D{ in_channels = 1, out_channels = 32, kernel_size = 3,
             padding = 1 },
  nn.ReLU(),
  nn.MaxPool2D{ kernel_size = 2 },
  nn.Conv2D{ in_channels = 32, out_channels = 64, kernel_size = 3,
             padding = 1 },
  nn.ReLU(),
  nn.MaxPool2D{ kernel_size = 2 },
  nn.Flatten(),
  nn.Linear{ in_features = 64 * 7 * 7, out_features = 128 },
  nn.ReLU(),
  nn.Linear{ in_features = 128, out_features = 10 },
}
```

## 优化器与损失

```lua
local criterion = nn.CrossEntropyLoss{ reduction = "mean" }
local opt = paddle.optimizer.Adam{
  parameters = net:parameters(),
  learning_rate = 0.001,
}
```

## 训练循环

```lua
local BATCH, EPOCHS = 64, 2

for epoch = 1, EPOCHS do
  local total_loss, n_batches = 0, 0
  local i0 = 0
  while i0 < tr_n do
    local i1 = math.min(i0 + BATCH, tr_n)
    local x = batch_of(tr_x, i0, i1)   -- 数据切片
    local y = batch_of(tr_y, i0, i1)
    local loss = criterion(net(x), y)
    total_loss = total_loss + loss:item()
    n_batches = n_batches + 1
    loss:backward()
    opt:step()
    opt:clear_grad()
    i0 = i1
  end
  print(("epoch %d  loss %.4f"):format(epoch, total_loss / n_batches))
end
```

要点:

- **表调用**:所有 paddle 构造函数与正式 API 用一张参数表
  `nn.Conv2D{ in_channels = 1, ... }`(位置、具名、混合三种形态都支持)
- **1-based label**:`CrossEntropyLoss` 的 label 是 1-based(0-9 → 1-10),
  `argmax` 返回的 index 也是 1-based,直接比较
- **显式 GC**:长训练循环里每 ~100 batch `collectgarbage("collect")`
  一次(逐 batch 的 Tensor shell 不会自动及时回收;详见
  [Tensor 文档](../api/tensor.html))

## 评估

```lua
local pred = paddle.argmax{ x = logits, axis = -1 }  -- 1-based index
local correct = 0
-- ...逐 batch 统计 pred == y 的数量
local acc = correct / te_n
print(("test accuracy %.4f"):format(acc))
```

## 运行

```bash
lua examples/mnist.lua
```

数据自动从 `build-test/mnist-data/` 读取(IDX 格式,下载与 MD5 校验见脚本头注释)。
