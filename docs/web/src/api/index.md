# API 参考

paddle.lua 的公开 API 与 Python PaddlePaddle 一一对应(命名铁律:忠实迁移,
仅 `numpy` 位置由 [Insight7](insight.html) 承担)。每个 API 一个独立页面;
模块首页(Overview)列出该模块全部 API。

> 标 ⚙ 的模块页由 `tools/gen/gen_api_docs.lua` 从源码 argrule schema
> **自动生成**,与实现始终同步;未标的是手写导读。

## 顶层

- [paddle.Tensor](tensor.html) —— 张量类型:方法、属性、元方法
- [paddle 顶层算子](top/index.html) ⚙ —— 创建 / 逻辑 / 归约 / 排序(28 个)
- [paddle.autograd](autograd.html) —— `backward` / `grad` / `no_grad`
- [paddle.dtype](dtype.html) —— 数据类型常量与数值范围
- [paddle.device(place)](device.html) —— 设备构造与全局默认
- [paddle.save / paddle.load](serialization.html) —— 持久化
- [paddle 显存追踪(GC)](gc.html) —— 堆追踪与显存诊断
- [paddle.scope](scope.html) —— 作用域即回收(自家 API)

## paddle.nn

- [paddle.nn 总览](nn/index.html) —— Layer 基类、容器
- [paddle.nn.functional](nn/functional/index.html) ⚙ —— 激活 / 池化 / 函数式接口(49 个)
- [paddle.nn.initializer](nn/initializer/index.html) ⚙ —— Normal / Uniform / Xavier / Kaiming / Constant / Assign,`calculate_gain`
- [paddle.nn 层类](nn/layers/index.html) ⚙ —— 激活 28 / 卷积 6 / 池化 12 / 归一化 / 损失 / Linear / 通用层

## 训练与数据

- [paddle.optimizer](optimizer/index.html) ⚙ —— Optimizer / SGD / Adam / Momentum
- [paddle.io](io/index.html) ⚙ —— Dataset / Sampler / DataLoader
- [paddle.jit](jit/index.html) ⚙ —— trace

## 视觉

- [paddle.vision.transforms](vision/transforms/index.html) ⚙
- [paddle.vision.datasets](vision/datasets/index.html) ⚙ —— MNIST / FashionMNIST / Cifar10
- [paddle.vision.models](vision/models/index.html) ⚙ —— resnet18 / 34 / 50

## 工具

- [paddle.utils](utils/index.html) ⚙ —— download / cpp_extension

---

缺的模块(其余 `paddle.*` 子模块、Tensor 算子方法批量挂载)随实现阶段补;
对应设计契约见仓库 `docs/migration/plan/api/`。
