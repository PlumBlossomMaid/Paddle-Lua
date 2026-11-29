# 数据类型(dtype)

数据类型常量与数值范围查询(全部挂在 `paddle` 顶层:`paddle.float32`、
`paddle.finfo` 等;**没有 `paddle.dtype` 子表**)。

## 数据类型常量

`paddle.<dtype>` 的值就是**规范名字符串本身**(`paddle.float32 == "float32"`),
所以传常量与传字符串等价:

```lua
paddle.cast{ x, paddle.float32 }   -- 与 paddle.cast{ x, "float32" } 相同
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

**别名**(与上游 `dtype.py` 一致,指向同一值):`short`→int16、`int`→int32、
`long`→int64、`float`→float32、`half`→float16、`double`→float64、
`cfloat`→complex64、`cdouble`→complex128、`raw`→pstring。

## 函数

| 函数 | 说明 |
|---|---|
| `paddle.finfo(dtype)` | 浮点范围:`bits` / `eps` / `min` / `max` / `tiny` / `smallest_normal` / `resolution` |
| `paddle.iinfo(dtype)` | 整数范围:`bits` / `min` / `max` |
| `paddle.get_default_dtype()` | 当前默认 dtype(默认 `float32`) |
| `paddle.set_default_dtype(dtype)` | 设置默认 dtype |

## 示例

```lua
local paddle = require "paddle"

print(paddle.float32)              -- float32
print(paddle.finfo(paddle.float32).eps)   -- 1.1920928955078125e-07
print(paddle.iinfo("int32").max)          -- 2147483647
```

> 📌 参数只接受 **dtype 值**(字符串/常量),**裸数字被拒绝**
> (`paddle.cast{x, 5}` 报错)——防止内部枚举值泄漏到用户侧。
