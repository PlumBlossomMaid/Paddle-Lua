# paddle.Tensor

`paddle.Tensor` 是 paddle.lua 的核心类型(sol2 usertype)。方法分三层:
**核心方法**(手写绑定)、**算子方法**(`x:abs()` 等,由生成器批量挂载,
签名与顶层函数共用同一张 argrule 规则表)、**元方法**(Lua 运算符)。

## 核心方法

| 方法 | 说明 |
|---|---|
| `x:backward([gradient])` | 反向传播;与 `paddle.autograd.backward` 同底层 |
| `x:item()` | 取元素为 Lua 标量(0-d 或带坐标) |
| `x:to_insight()` | 转 `insight.Array`(numpy→Insight,D26) |
| `x:from_insight(arr)` | 从 `insight.Array` 建 Tensor |
| `x:clone()` | 深拷贝 |
| `x:detach()` | 断开 autograd(共享内存) |
| `x:clear_grad()` | 清梯度 |
| `x:to{ place=..., dtype=... }` | 换 place / 换 dtype |
| `x:cpu()` | 拷贝到 CPU |
| `x:tolist()` | 转嵌套 Lua 表 |
| `x:fill_(v)` | 就地填充 |
| `x:copy_(src)` | 就地拷贝 |
| `x:register_hook(fn)` | 反向钩子 |
| `x:element_size()` | 单元素字节数 |

## 属性(方法形式)

| 属性 | 说明 |
|---|---|
| `x:shape()` | 形状,返回 `pl.List`(1-based 尺寸) |
| `x:ndim()` | 维数 |
| `x:dtype()` | 数据类型(`paddle.dtype` 值) |
| `x:place()` | 所在设备(`paddle.Place` 值) |
| `x:stop_gradient()` / `x:set_stop_gradient(v)` | 是否阻断梯度(**不是** `requires_grad`) |
| `x:grad()` | 梯度(无梯度时 nil) |
| `x:name()` / `x:set_name()` | 调试名 |
| `x:T()` | 转置视图 |

## 元方法

| Lua 写法 | 对应 |
|---|---|
| `x[i]` / `x[{i,j}]` / `x[{"1:3", ":"}]` | 索引与切片(1-based;字符串切片语法) |
| `x[i] = v` | 就地写入 |
| `x + y`、`x - y`、`x * y`、`x / y`、`-x` | 算术(逐元素) |
| `x == y` | 逐元素比较(**返回 Tensor**,不是布尔) |
| `#x` / `x:len()` | 第一维尺寸(5.1 显式 `x:len()`) |
| `tostring(x)` | 形状/类型摘要 |

## 示例

```lua
local paddle = require "paddle"

local x = paddle.randn{2, 3}
print(x:shape())          -- {2, 3}
print(x:dtype())          -- float32

-- 索引(1-based)+ 切片
local row  = x[1]          -- 第一行
local cols = x[{"1:2", ":"}]  -- 前两行(闭区间,1-based)

-- autograd
x:set_stop_gradient(false)
local y = x * 2
y:backward()
print(x:grad())           -- 全 2
```

## 与 Python 的差异

- **1-based 索引**:`x[1]` 是第一行;切片 `{i,j}` 是闭区间(上游 Python
  是左闭右开)
- **`x:numpy()` → `x:to_insight()`**:numpy 的位置由 Insight7 承担
- **方法即属性**:属性以方法形式暴露(`x:shape()`),与 Lua 无属性访问的
  usertype 惯例一致
