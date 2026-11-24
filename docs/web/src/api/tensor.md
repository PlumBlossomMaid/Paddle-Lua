# paddle.Tensor

`paddle.Tensor` 是 paddle.lua 的核心类型(sol2 usertype)。方法分三层:
**核心方法**(C++ 绑定 + Lua 包装)、**算子方法**(`x:abs()` 等,由生成器
批量挂载,签名与顶层函数共用同一张 argrule 规则表)、**元方法**(Lua 运算符)。

## 核心方法(已落地)

| 方法 | 说明 |
|---|---|
| `x:shape()` | 形状,Lua 表(1-based 尺寸) |
| `x:ndim()` | 维数 |
| `x:dtype()` | 数据类型(`paddle_core.PD_DTYPE_*` 枚举值;显示名用 `paddle.dtype.to_name`) |
| `x:numel()` | 元素总数 |
| `x:is_contiguous()` | 是否连续 |
| `x:place_kind_index()` | 所在设备(kind + 0-based 设备号) |
| `x:item([i])` | 取元素为 Lua 标量;0-d 直接取,带 1-based 平铺下标 `x:item(i)` |
| `x:to_host_bytes()` | 原始字节(Lua 字符串) |
| `x:backward()` | 反向传播;与 `paddle.autograd.backward` 同底层,支持 `x:backward{grad_tensors=, retain_graph=}` |

> 📌 `item` 在 `paddle.jit.trace` 期间会报错而不是取值——用张量值
> 分支会冻结控制流(已知陷阱,提前挡掉)。

## 元方法

| Lua 写法 | 对应 |
|---|---|
| `x[i]` / `x[{i,j}]` / `x[{"1:3", ":"}]` | 索引与切片(1-based;字符串切片语法) |
| `x + y`、`x - y`、`x * y`、`x / y`、`-x` | 逐元素算术(**两侧须为 Tensor**;标量操作数随 broadcast 批次) |
| `x == y` | **未绑定** `__eq`(Lua 要求布尔;逐元素比较用 `paddle.equal{x, y}`) |
| `tostring(x)` | 形状/dtype/place 摘要(截断,不全量打印) |

> 索引赋值(`x[i] = v`)尚未绑定(`__newindex` 随后续批次)。

## 示例

```lua
local paddle = require "paddle"

local x = paddle.ones{2, 3}
print(x:shape())     -- {2, 3}
print(x:ndim())      -- 2
print(x:numel())     -- 6
print(x:item(1))     -- 1.0(1-based 平铺下标)

-- 切片(1-based,闭区间)
local row = x[1]              -- 第一行
local cols = x[{"1:2", ":"}]   -- 前两行

-- 逐元素算术(两侧都是 Tensor)
local y = x * x
```

## 完整契约面(随阶段落地)

`to{place/dtype}` / `clone` / `detach` / `to_insight` / `clear_grad` /
`register_hook` / `name` / `T` 等在契约文档
`docs/migration/plan/api/tensor.md` 中定义,随 P5+/P9 阶段落地;
算子方法(`x:abs()` / `x:sum()` 等)由生成器批量挂载。
