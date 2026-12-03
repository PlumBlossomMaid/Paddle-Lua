# paddle.lua

**paddle.lua** 是 PaddlePaddle 的 Lua 前端:`local paddle = require "paddle"`,
**不需要 Python 运行时**。

```lua
local paddle = require "paddle"

local x = paddle.ones{3, 4}
local w = paddle.ones{3, 4}
local y = paddle.multiply(x, w)      -- 逐元素
local s = paddle.sum{ x = y }         -- 全量归约

print(y:shape())          -- paddle.Size([3, 4])
print(s:ndim())           -- 0(标量)
print(paddle.float32)     -- "float32"
```

## 特性

- **零 Python 依赖** —— 发布产物里没有任何 `.py`,`ldd` 找不到 `libpython`
- **Lua 5.1 / 5.2 / 5.3 / 5.4 / LuaJIT 全兼容** —— 绑定层全部落在 Lua 5.1 语法子集上
- **Paddle 原生命名** —— `stop_gradient`、`place`、`axis`,不引入 PyTorch 惯例
- **1-based 索引** —— 面向用户的一切索引是 1-based,与 Lua 惯例一致
- **算子绑定自动生成** —— 从 Paddle 的 `ops.yaml` 生成,不手写
- **Insight7 顶替 numpy** —— 数组运算、互操作一流公民

## 安装

```bash
luarocks install paddle
```

> 📌 前置依赖:Lua 5.1+ 或 LuaJIT、PaddlePaddle C++ 库(libpaddle,
> 由本项目提供的无 Python 构建产物,见[构建指南](install.html))。

## 快速开始:MNIST

```lua
local paddle = require "paddle"
local nn     = paddle.nn

local model = nn.Sequential()
  :add(nn.Conv2D{ in_channels = 1, out_channels = 8, kernel_size = 5 })
  :add(nn.ReLU())
  :add(nn.MaxPool2D{ kernel_size = 2 })
  :add(nn.Flatten())
  :add(nn.Linear{ in_features = 392, out_features = 10 })

local opt = paddle.optimizer.SGD{ learning_rate = 0.01,
                                   parameters = model:parameters() }
```

完整可运行示例见 [tutorials/](tutorials/index.html)。

## API 文档

| 模块 | 说明 |
|---|---|
| [paddle.Tensor](api/tensor.html) | 张量类型:方法、属性、元方法 |
| [paddle 顶层算子](api/top/index.html) | 创建/逻辑/数学/归约算子(48 个,每算子一页) |
| [paddle.nn](api/nn/index.html) | Layer 基类、容器与层类总览 |
| [paddle.nn.functional](api/nn/functional/index.html) | 函数式接口(51 个,每函数一页) |
| [paddle.nn 层类](api/nn/layers/index.html) | 激活/卷积/池化/归一化/损失(60+ 层,每类一页) |
| [paddle.optimizer](api/optimizer/index.html) | 优化器 |
| [paddle.io](api/io/index.html) | Dataset / Sampler / DataLoader |
| [paddle.autograd](api/autograd.html) | 自动微分 |
| [paddle.vision.transforms](api/vision/transforms/index.html) | 图像变换 |
| [paddle.vision.models](api/vision/models/index.html) | resnet18 / 34 / 50 |

## 与 Python Paddle 的关系

paddle.lua 是 Python Paddle API 的**忠实迁移**:API 名字、参数名、
默认值与 Paddle 一致;numpy 的位置由 [Insight7](api/insight.html) 承担。
迁移标注与设计文档见仓库 `docs/migration/`。

---

更多: [安装](install.html) · [教程](tutorials/index.html) · [API 参考](api/index.html)
