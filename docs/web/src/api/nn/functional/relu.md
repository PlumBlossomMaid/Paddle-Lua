# paddle.nn.functional.relu

> 由 `tools/gen/gen_api_docs.lua` 从 `lua/paddle/nn/functional.lua` 的 argrule schema 自动生成。**不要手改** —— 改 API 请改源码再重跑生成器。

`paddle.nn.functional.relu( x, [inplace] )`

**参数**

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|
| `x` | `Tensor` | ✓ | `` | input tensor |
| `inplace` | `boolean` |  | `false` | in-place variant (generator M2) |

## 代码示例

```lua
-- Example: paddle.nn.ReLU
local paddle = require "paddle"
local nn = paddle.nn

local x = paddle.full{ {2, 3}, -1.0 }   -- 全 -1(ReLU 把负数变 0)
local y = nn.ReLU{}(x)                   -- 无参构造,实例直接调用
print(y:shape())                         -- {2, 3}
print(y:item(1))                         -- 0.0

-- 等价函数式:paddle.nn.functional.relu{ x }
```

