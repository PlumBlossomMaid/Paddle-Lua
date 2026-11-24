# paddle.scope

**这是 paddle-lua 自己的 API**(上游无 `paddle.scope`):作用域结束时
立即回收作用域内部的中间 tensor,而不是等下一次自动 GC。

## 函数

| 函数 | 说明 |
|---|---|
| `paddle.scope(fn)` | 运行 `fn`,退出时若内存水位上涨则做一次全量 GC;返回 `fn` 的返回值 |
| `paddle.scope.enable(v)` | 开/关(默认开) |
| `paddle.scope.threshold(bytes)` | 水位上涨超过 `bytes` 才施压(默认 0 = 涨了就收) |

## 示例

```lua
local paddle = require "paddle"

local result = paddle.scope(function()
  -- 这里构造的一堆中间 tensor 出作用域即释放
  local a = paddle.ones{512, 512}
  local b = paddle.multiply(a, a)
  local c = paddle.sum{ x = b }
  return c          -- 返回值仍被引用,不会被误收
end)
-- 此刻 a/b 的内存已经回收(而不是等下一次自动 GC)
```

## 语义要点

- **保守回收**:`fn` 返回值与被闭包捕获的对象仍有引用,Lua GC 不会误收
  ——scope 是"建议性回收",永远不是正确性依赖
- **错误路径同样施压**:出错时水位比较照常执行后再抛出
- 推理 / 数据预处理 / 逐批训练等"中间产物多、生命周期短"的场景收益最大

> 📌 与 GC 九层机制的关系:scope 是九层方案中唯一用户可见的层,
> 其余(堆追踪 / OOM 回调)默认自动工作,见 [显存追踪](gc.html)。
