# CIFAR-10 图像分类

> 判据:ResNet18,10 epoch,测试集准确率 > 78%(M2 3.4 验收;实测 0.7905)。
> 完整脚本:仓库 `examples/cifar10.lua`。

## 数据与增强

```lua
local paddle = require "paddle"
local vision = paddle.vision

-- CIFAR-10 统计量(逐通道归一化)
local MEAN = { 0.4914, 0.4822, 0.4465 }
local STD  = { 0.2023, 0.1994, 0.2010 }

local train_t = vision.transforms.Compose{
  transforms = {
    vision.transforms.RandomCrop{ size = 32, padding = 4 },
    vision.transforms.RandomHorizontalFlip{},
    vision.transforms.Normalize{
      mean = { MEAN[1]*255, MEAN[2]*255, MEAN[3]*255 },
      std  = { STD[1]*255,  STD[2]*255,  STD[3]*255  },
      data_format = "HWC",
    },
    vision.transforms.ToTensor{},   -- HWC uint8 → CHW f32 /255
  },
}

local train_ds = vision.datasets.Cifar10{
  data_file = CIFAR_TAR,            -- 本地归档,零网络
  mode = "train",
  transform = train_t,
}
```

## 模型

```lua
local net = vision.models.resnet18{ num_classes = 10 }
```

> 📌 `resnet18/34/50` 的 `fc`(Linear)默认全零初始化,训练前需显式初始化
> (`examples/cifar10.lua` 用 no_grad 下 gaussian,同 MNIST 教程的做法)。

## 训练

```lua
local criterion = paddle.nn.CrossEntropyLoss{}
local opt = paddle.optimizer.Adam{
  parameters = net:parameters(),
  learning_rate = 0.001,
}

for epoch = 1, 10 do
  for _, batch in train_loader:iter() do
    local x, y = batch[1], batch[2]
    local loss = criterion(net(x), y)
    loss:backward()
    opt:step()
    opt:clear_grad()
  end
  -- 学习率手动衰减(调度器随后续批次落地)
end
```

要点与 MNIST 教程相同:表调用、1-based label、显式 GC。额外注意:

- `Normalize` 在 `ToTensor` **之前**时作用在 `uint8`(0-255)上,所以
  mean/std 要乘 255(见上面代码)
- `DataLoader` 用 `for _, batch in loader:iter()`(双返回值,只取第二个)
