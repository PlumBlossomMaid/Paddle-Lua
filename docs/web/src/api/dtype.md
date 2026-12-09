# 数据类型(dtype)

数据类型常量与数值范围查询(常量挂在 `paddle` 顶层:`paddle.float32`、
`paddle.finfo` 等;`paddle.dtype` 是藏着这几个转换/查询函数的模块表,
对应 Python 的 `paddle.dtype` 类)。

## 数据类型常量

`paddle.<dtype>` 的值是一个 **dtype 对象**(每种 dtype 一个单例),
不是裸字符串 —— 与 Python 一致:`t.dtype` 是 `paddle.dtype` 的实例,
`t.dtype == "float32"` 为 **假**,只有 `t.dtype == paddle.float32` 为真。
所以比较一律写成:

```lua
if x.dtype == paddle.float32 then ... end        -- 真
print(tostring(x.dtype))                          -- "float32"
```

**传参**时对象与名字串都收 —— 两者等价:

```lua
paddle.cast{ x, paddle.float32 }   -- 与 paddle.cast{ x, "float32" } 相同
paddle.cast{ x, "float32" }
```

| 常量 | 说明 |
|---|---|
| `paddle.bool` | 布尔 |
| `paddle.uint8` / `int8` | 8 位整数 |
| `paddle.uint16` / `int16` | 16 位整数 |
| `paddle.uint32` / `int32` | 32 位整数 |
| `paddle.uint64` / `int64` | 64 位整数 |
| `paddle.float16` / `bfloat16` | 半精度 |
| `paddle.float32` / `float64` | 单/双精度 |
| `paddle.complex64` / `complex128` | 复数 |
| `paddle.pstring` | 字符串(上游 `raw`) |
| `paddle.float8_e4m3fn` / `float8_e5m2` | 8 位浮点(计算支持随 C++ 侧) |

**别名**(与上游 `dtype.py` 一致,**指向同一个 dtype 对象**):`short`→int16、
`int`→int32、`long`→int64、`float`→float32、`half`→float16、
`double`→float64、`cfloat`→complex64、`cdouble`→complex128、`raw`→pstring。
因此 `paddle.float == paddle.float32` 为真。

## 函数

| 函数 | 说明 |
|---|---|
| `paddle.finfo(dtype)` | 浮点范围:`bits` / `eps` / `min` / `max` / `tiny` / `smallest_normal` / `resolution` |
| `paddle.iinfo(dtype)` | 整数范围:`bits` / `min` / `max` |
| `paddle.get_default_dtype()` | 当前默认 dtype(默认 `float32`,返回 dtype 对象) |
| `paddle.set_default_dtype(dtype)` | 设置默认 dtype(接受对象或名字串) |
| `paddle.dtype.to_pd_dtype(v)` | 转 C 侧枚举值(对象、名字串、枚举都收) |
| `paddle.dtype.to_name(v)` | 取规范名字串 |

## 示例

```lua
local paddle = require "paddle"

print(paddle.float32)                     -- float32
print(paddle.float32 == "float32")        -- false(与 Python 一致)
print(paddle.finfo(paddle.float32).eps)   -- 1.1920928955078125e-07
print(paddle.iinfo("int32").max)          -- 2147483647
```

> 📌 参数只接受 **dtype 值**(dtype 对象 / 字符串),**裸数字被拒绝**
> (`paddle.cast{x, 5}` 报错)——防止内部枚举值泄漏到用户侧。
