# paddle.device(place)

设备(place)构造与全局默认设备。

## Place 构造器

| 构造器 | 说明 |
|---|---|
| `paddle.CPUPlace()` | CPU |
| `paddle.CUDAPlace(dev_id)` | GPU;省略 `dev_id` = 自动选择(内部 -1) |
| `paddle.CUDAPinnedPlace()` | 锁页内存(CUDA host pinned) |
| `paddle.XPUPlace(dev_id)` / `XPUPinnedPlace()` | 昆仑芯 XPU |
| `paddle.IPUPlace(dev_id)` | IPU |
| `paddle.CustomPlace(dev_type, dev_id)` | 自定义硬件 |

## 通用构造与全局状态

| 函数 | 说明 |
|---|---|
| `paddle.device(spec)` | 按字符串构造:`"cpu"`、`"gpu:0"`、`"xpu:1"`…;传 place 表原样返回 |
| `paddle.get_device()` | 当前默认设备(字符串,如 `"cpu"` / `"gpu:0"`) |
| `paddle.set_device(spec)` | 设置默认设备;返回对应 place |
| `paddle.is_compiled_with_cuda()` | 构建是否含 CUDA |

## 示例

```lua
local paddle = require "paddle"

local cpu = paddle.CPUPlace()
local gpu = paddle.device("gpu:0")     -- 与 CUDAPlace(0) 等价

paddle.set_device("cpu")
print(paddle.get_device())             -- cpu

local x = paddle.zeros{ 1, 2, 3 }      -- 建在默认设备上
```

> 📌 命名用 Paddle 自己的 `place`,不是 PyTorch 的 `device`(C12)。
> 张量迁移接口(`x:to{place=...}`)见 [Tensor](tensor.html) 的契约面,
> 随 P5+ 落地。
