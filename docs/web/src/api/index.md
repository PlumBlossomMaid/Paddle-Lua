# API 参考

paddle.lua 的公开 API 与 Python PaddlePaddle 一一对应(命名铁律:忠实迁移,
仅 `numpy` 位置由 [Insight7](insight.html) 承担)。以下按模块列出。

> 标 ⚙ 的页面由 `tools/gen/gen_api_docs.lua` 从源码 argrule schema **自动生成**,
> 与实现始终同步;未标的是手写导读。

## 顶层

- [paddle.Tensor](tensor.html) —— 张量类型:方法、属性、元方法
- [paddle 顶层算子](top.html) ⚙ —— 创建 / 逻辑 / 归约 / 排序
- [paddle.autograd](autograd.html) —— `backward` / `grad` / `no_grad`

## paddle.nn

- [paddle.nn.functional](nn/functional.html) ⚙ —— 激活 / 池化 / 函数式接口
- [层类 · 激活](nn/layers/activation.html) ⚙
- [层类 · 卷积](nn/layers/conv.html) ⚙
- [层类 · 池化](nn/layers/pooling.html) ⚙
- [层类 · 归一化](nn/layers/norm.html) ⚙
- [层类 · 损失](nn/layers/loss.html) ⚙
- [paddle.nn.Linear](nn/layers/linear.html) ⚙
- [通用层](nn/layers/common.html) ⚙

## 训练与数据

- [paddle.optimizer](optimizer.html) ⚙ —— SGD / Adam / Momentum
- [paddle.io](io.html) ⚙ —— Dataset / Sampler / DataLoader

## 视觉

- [paddle.vision.transforms](vision/transforms.html) ⚙
- [paddle.vision.datasets](vision/datasets/index.html)? 见 [MNIST](vision/datasets/mnist.html) ⚙ / [Cifar10](vision/datasets/cifar10.html) ⚙ / [FashionMNIST](vision/datasets/fashion_mnist.html) ⚙
- [paddle.vision.models](vision/models.html) ⚙ —— resnet18 / 34 / 50

---

缺的模块(`paddle.jit`、`paddle.utils.cpp_extension`、`paddle.vision.datasets/models`)
正在补;对应设计契约见仓库 `docs/migration/plan/api/`。
