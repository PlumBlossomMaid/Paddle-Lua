# paddle.Tensor

`paddle.Tensor` 是 paddle.lua 的核心类型(sol2 usertype)。方法分三层:
**核心方法**(C++ 绑定 + Lua 包装)、**算子方法**(`x:abs()` / `x:sum{axis=1}`
等——即顶层 argrule 函数把张量绑到 `x` 槽;位置调用 `x:add(y)` 与表调用
`x:sum{axis=1}` 都行,拼错的键照旧被 argrule 拒绝)、**元方法**(Lua 运算符)。

## 算子方法(已挂载)

一元 `abs` `sqrt` `square` `log` `log10`;二元 `add` `subtract` `multiply`
`divide` `maximum` `minimum`;比较 `equal` `not_equal` `greater_than`
`greater_equal` `less_than` `less_equal`;归约 `sum` `mean` `argmax` `argsort`
`topk`;形状/类型 `unsqueeze` `cast`。方法与顶层函数共用同一张 argrule
规则表——`x:sum{axis=1}` ≡ `paddle.sum{x, axis=1}`,`x:sum()` 即全量归约。
`x:clone()` / `x:T` 等核心方法优先于算子方法;列表输入算子(`stack`/`concat`)
与创建类(`zeros` 等)不做方法。

## 核心方法(已落地)

| 方法 | 说明 |
|---|---|
| `x:shape()` | 形状,Lua 表(1-based 尺寸) |
| `x.ndim` | 维数 |
| `x.dtype` | 数据类型,**dtype 对象**(`x.dtype == paddle.float32`;`tostring(x.dtype)` 给规范名 `"float32"`);需 C 侧枚举时用 `paddle.dtype.to_pd_dtype(x.dtype)` |
| `x:numel()` | 元素总数 |
| `x:len()` | Python `len(x)` == 第一维尺寸(0-d 报错);5.1 用此显式方法,5.2+ 也绑了 `#x` |
| `x.place` | 属性,`Place` 值(`x.place == paddle.CPUPlace()`;与 `x.T` 同为属性) |
| `x:is_contiguous()` | 是否连续 |
| `x:place_kind_index()` | 所在设备(kind + 0-based 设备号) |
| `x:item([i])` | 取元素为 Lua 标量;0-d 直接取,带 1-based 平铺下标 `x:item(i)` |
| `x:to_host_bytes()` | 原始字节(Lua 字符串) |
| `x:clone()` | 深拷贝,**留在计算图里**(等价 `assign`,梯度可回传) |
| `x:detach()` | **共享存储**的新张量,切断计算图(新 autograd 元,`stop_gradient=true`) |
| `x:clear_gradient([set_to_zero])` / `x:clear_grad()` | 释放累积梯度;`set_to_zero=true`(默认)就地置零,`false` 释放缓冲 |
| `x.name` / `x:set_name(s)` | 调试用名字(getter/setter 对) |
| `x:register_hook(fn)` | 反向梯度钩子;`fn(grad)` 收到进来的梯度,可返回替换梯度或 nil 保留;返回带 `:remove()` 的 helper。`stop_gradient=true` 报错 |
| `x:retain_grads()` / `x:retain_grad()` | 让**非叶子**张量在 backward 后也填 `x.grad`(叶子本来就保留,空操作)。不加的话非叶子的 `x.grad` 是 nil,与 Python 的 `None` 一致 |
| `x:to_insight()` | 值 → `insight.Array`(D26:numpy 位置的互操作面;按 host 字节拷贝,需装 Insight7)。反向 `paddle.from_insight(arr)` → 新 CPU Tensor |
| `x:element_size()` | 该 dtype 单元素字节数(float32=4,bool=1) |
| `x:tolist()` | 嵌套 Lua 表(0-d 解包为标量;strided 视图走物化布局) |
| `x:backward()` | 反向传播;与 `paddle.autograd.backward` 同底层,支持 `x:backward{grad_tensors=, retain_graph=}` |

> 📌 `item` 在 `paddle.jit.trace` 期间会报错而不是取值——用张量值
> 分支会冻结控制流(已知陷阱,提前挡掉)。

## 元方法

| Lua 写法 | 对应 |
|---|---|
| `x[i]` / `x[{i,j}]` / `x[{"1:3", ":"}]` | 索引与切片(1-based;字符串切片语法) |
| `x + y`、`x - y`、`x * y`、`x / y`、`-x` | 逐元素算术;**一侧是 `number` 时按另一侧的 shape/dtype 广播**(`x + 5`、`5 - x`,与 Python 的 `t + 5` 一致) |
| `x == y` | **未绑定** `__eq`(Lua 要求布尔;逐元素比较用 `paddle.equal{x, y}`) |
| `x:shape()` | 返回 **`paddle.Size`**(与 Python `Tensor.shape` 同型):物理数组 + 元表,`#s` / `s[i]`(1-based,负索引从尾) / `table.concat` / 作为 shape 实参传算子全部照旧;`tostring` 为 `paddle.Size({2, 3})`;两个 Size 之间 `==` 逐维比较 |
| `tostring(x)` | Paddle 同款 repr:**`[]` 换成 `{}`、布尔值小写 `true`/`false`**:`Tensor(shape={2, 3}, dtype=float32, place=Place(cpu), stop_gradient=true, {{1., 1., 1.}, ...})`;超过 1000 个元素按 numpy 规则截断(每维首尾 3 个 + `...`) |

> 索引赋值(`x[i] = v`)尚未绑定(`__newindex` 随后续批次)。

## 示例

```lua
local paddle = require "paddle"

local x = paddle.ones{2, 3}
print(x:shape())     -- paddle.Size({2, 3})
print(x.ndim)      -- 2
print(x:numel())     -- 6
print(x:item(1))     -- 1.0(1-based 平铺下标)

-- 切片(1-based,闭区间)
local row = x[1]              -- 第一行
local cols = x[{"1:2", ":"}]   -- 前两行

-- 逐元素算术(两侧都是 Tensor,或一侧是 number)
local y = x * x
local z = x + 5              -- 标量按 x 的 shape/dtype 广播

-- detach:共享存储、切断计算图(梯度不回传)
local d = x:detach()
print(d.stop_gradient)     -- true(新 autograd 元)

-- clear_gradient:就地清零累积梯度(set_to_zero=false 则释放缓冲)
local w = paddle.ones{ 2 }
w:set_stop_gradient(false)
local loss = paddle.sum{ w * w }
loss:backward()              -- w.grad 累积
w:clear_gradient()           -- w.grad 变为 0
w:clear_gradient{ set_to_zero = false }  -- 释放 grad 缓冲

-- tolist:嵌套 Lua 表
local a = paddle.to_tensor{ { 1.5, 2.5 }, { 3.5, 4.5 } }
print(a:tolist()[2][1])      -- 3.5

-- print 输出 Paddle 同款 repr([]→{},布尔小写 true/false)
print(x)
-- Tensor(shape={2, 3}, dtype=float32, place=Place(cpu), stop_gradient=true,
--        {{1., 1., 1.},
--         {1., 1., 1.}})
```

## 完整契约面(随阶段落地)

`to{place/dtype}` ✅ / `clone` ✅ / `T` ✅ / `detach` ✅ / `clear_grad` ✅ /
`name` ✅ / `element_size` ✅ / `tolist` ✅ / `register_hook` ✅ /
`to_insight` ✅(拷贝语义;DLPack 零拷贝见 Q-22)/ 其余静态侧属性在契约文档
`docs/migration/plan/api/tensor.md` 中定义,随 P5+/P9 阶段落地;
算子方法(`x:abs()` / `x:sum()` 等)由生成器批量挂载。
`x:clone()` 是留在计算图里的深拷贝(等价 `assign`,梯度可回传一阶)——
Python 侧同一个 `assign_ad_func`(`eager_method.cc:917`);顶层
`paddle.clone(x)` 亦可用。`x:detach()` 走 `eager_method.cc:1441` 的语义
(共享存储 + 新 autograd 元,不再传播梯度);`x:clear_gradient()` 走
`eager_method.cc:1066`。`x.T` 返回维度反转的转置(1-D 返回自身;
Python 同语义,返回 strided 视图)。
