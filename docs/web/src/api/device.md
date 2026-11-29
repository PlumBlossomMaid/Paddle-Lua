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
| `paddle.device.set_device(spec)` | 设置默认设备;返回对应 place |
| `paddle.device.get_device()` | 当前默认设备(字符串,如 `"cpu"` / `"gpu:0"`) |
| `paddle.is_compiled_with_cuda()` | 构建是否含 CUDA(顶层;其余 `is_compiled_with_*` 未做) |

## 示例

```lua
local paddle = require "paddle"

local cpu = paddle.CPUPlace()
local gpu = paddle.CUDAPlace(0)

paddle.device.set_device("cpu")
print(paddle.device.get_device())      -- cpu
print(paddle.is_compiled_with_cuda())  -- false(CPU 构建)

local x = paddle.zeros{ 1, 2, 3 }      -- 建在默认设备上
```

> 📌 命名用 Paddle 自己的 `place`,不是 PyTorch 的 `device`(C12)。
> 张量迁移接口(`x:to{place=...}`)见 [Tensor](tensor.html) 的契约面,
> 随 P5+ 落地。
