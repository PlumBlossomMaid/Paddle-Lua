# Insight7(numpy 替身)

[Insight7](https://github.com/PlumBlossomMaid/Insight7) 在 paddle-lua 生态里
顶替 **numpy** 的位置(D26):一等公民、软强制依赖。

## 已在哪些场景落地

| 场景 | 行为 |
|---|---|
| `paddle.vision.datasets.MNIST/Cifar10` 的 `get(i)` | 返回 `insight.Array` 图像 |
| `paddle.vision.transforms` | Normalize / Resize 在 Insight 层运算 |
| 训练数据管线 | DataLoader 的 collate 边界 |

## 命名规则

**参数类型即 numpy 对象的入口换 Insight**(numpy 在 Lua 生态的位置由
Insight7 顶替,D26),其余 API 一律忠实迁移(如 `paddle.to_tensor` 不改名)。

## 未落地部分(契约面)

逐 Tensor 的 `x:to_insight()` / `paddle.from_insight(arr)` 互转接口在
契约文档 `docs/migration/plan/api/tensor.md` 中定义,随 P5+/P9 落地
(当前跨层互转走 dataset/transform 边界)。

## 缺失时的行为

Insight7 缺失时相关入口报**可操作的错误**(装哪个 rock、怎么装),
不是 `module not found`。
