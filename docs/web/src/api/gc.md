# paddle 显存追踪(GC)

Torch7 风格的堆追踪与显存诊断。**默认开启**(D6)。

## 函数

| 函数 | 说明 |
|---|---|
| `paddle.set_heap_tracking(on)` | 开/关堆追踪(参数是 boolean;关掉会清零全局账本) |
| `paddle.heap_tracking()` | 当前是否开启(boolean) |
| `paddle.tracked_bytes()` | 跨所有 lane 的活跃 tensor 字节数总和 |

## 示例

```lua
local paddle = require "paddle"

print(paddle.heap_tracking())       -- true(默认)
local a = paddle.zeros{1000, 1000}
print(paddle.tracked_bytes())       -- ~4,000,000(float32)
paddle.set_heap_tracking(false)
```

## 机制

堆追踪是九层 GC 机制的用户可见层:每块 tensor 分配都记账(±1MB 批量、
softmax 放大系数防突发),OOM 时触发回调做全量 GC。训练循环里
**不需要手动 `collectgarbage`**——长训练显存不会阶梯式增长
(M2 3.3 验收:240 步全程不手动 GC,峰值 ≤ 基线 + 16MB)。

> 📌 训练脚本里出现 0xC0000005 崩溃通常是显存累积;`examples/mnist.lua`
> 每 100 batch 显式 GC 一次是旧写法,现在默认追踪下已不需要。
