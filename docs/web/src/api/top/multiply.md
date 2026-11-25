# paddle.multiply

> 由 `tools/gen/gen_api_docs.lua` 从 `lua/paddle/top_ops.lua` 的 argrule schema 自动生成。**不要手改** —— 改 API 请改源码再重跑生成器。

`paddle.multiply( x, y )`

**参数**

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|
| `x` | `Tensor` | ✓ | `` | first tensor |
| `y` | `Tensor` | ✓ | `` | second tensor |

## 代码示例

```lua
-- Example: paddle.multiply
local paddle = require "paddle"

local a = paddle.full{ {2, 2}, 2.0 }
local b = paddle.full{ {2, 2}, 3.0 }
local y = paddle.multiply{ a, b }   -- element-wise a * b
print(y:item(1))                    -- 6.0

-- 逐元素减法 / 除法 / 最大 / 最小同形:paddle.subtract / divide / maximum / minimum
```

