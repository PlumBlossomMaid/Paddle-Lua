# paddle.matmul

> 由 `tools/gen/gen_api_docs.lua` 从 `lua/paddle/top_ops.lua` 的 argrule schema 自动生成。**不要手改** —— 改 API 请改源码再重跑生成器。

`paddle.matmul( x, y, [transpose_x], [transpose_y] )`

**参数**

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|
| `x` | `Tensor` | ✓ | `` | first tensor (>= 1-D) |
| `y` | `Tensor` | ✓ | `` | second tensor (>= 1-D) |
| `transpose_x` | `boolean` |  | `false` | transpose the last two dims of x (default false) |
| `transpose_y` | `boolean` |  | `false` | transpose the last two dims of y (default false) |

## 代码示例

```lua
-- Example: paddle.matmul
local paddle = require "paddle"

local a = paddle.to_tensor{ { 1.5, 2.0 }, { 3.0, 4.0 } }
local b = paddle.to_tensor{ { 5.5, 6.0 }, { 7.0, 8.0 } }

print("matmul:       ", paddle.matmul(a, b):tolist()[1][1])   -- 1.5*5.5 + 2*7 = 22.25
print("matmul transY:", paddle.matmul{ a, b, transpose_y = true }:tolist()[1][1])  -- 1.5*5.5 + 2*6 = 20.25
```

