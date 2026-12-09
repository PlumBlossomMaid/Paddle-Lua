# paddle.to_tensor

> 由 `tools/gen/gen_api_docs.lua` 从 `lua/paddle/top_ops.lua` 的 argrule schema 自动生成。**不要手改** —— 改 API 请改源码再重跑生成器。

`paddle.to_tensor( data, [dtype], [place], [stop_gradient] )`

**参数**

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|
| `data` | `any` | ✓ | `` | number / nested table of numbers / Tensor (creation.py:1689) |
| `dtype` | `dtype` |  | `` | float32 / int32 / int64; nil = the default dtype (float32) |
| `place` | `any` |  | `` | core place handle; nil = current default device |
| `stop_gradient` | `boolean` |  | `true` | default true (creation.py:1690) |

## 代码示例

```lua
-- Example: paddle.to_tensor
local paddle = require "paddle"

-- nested Lua table -> tensor: lands on the default dtype (float32) whether or
-- not the values are whole; ask for int64 explicitly when you need integers.
local a = paddle.to_tensor{ { 1.5, -2.0 }, { 0.25, 4.0 } }
print("shape:", a:shape()[1], a:shape()[2])
print("first:", a:item(1))

local b = paddle.to_tensor{ { 1, 2, 3 }, dtype = "int32" }
print("int32 third:", b:item(3))
print("int32 dtype:", tostring(b.dtype))

local c = paddle.to_tensor{ { 1, 2, 3 }, dtype = "int64" }
print("int64 dtype:", tostring(c.dtype))
```

