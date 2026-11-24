# Insight7(numpy 替身)

[Insight7](https://github.com/PlumBlossomMaid/Insight7) 在 paddle-lua 生态里
顶替 **numpy** 的位置(D26):一等公民、软强制依赖。

## 与 paddle 互转

```lua
local paddle  = require "paddle"
local insight = require "insight"

-- Tensor -> insight.Array(numpy() 的对应)
local t = paddle.randn{2, 3}
local a = t:to_insight()

-- insight.Array -> Tensor(from_numpy 的对应)
local t2 = paddle.from_insight(a)
```

命名规则:**参数类型即 numpy 对象的入口换 Insight**
(`x:numpy()` → `x:to_insight()`、`paddle.from_numpy` → `paddle.from_insight`),
其余 API 一律忠实迁移(如 `paddle.to_tensor` 不改名)。

## 何时需要它

- `paddle.np` / `paddle.from_insight` / Tensor 的 `to_insight`
- `paddle.vision.transforms`(图像预处理)

Insight7 缺失时这些入口会报**可操作的错误**(装哪个 rock、怎么装),不是
`module not found`。
