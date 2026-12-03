# paddle.nn.ReLU

> 由 `tools/gen/gen_api_docs.lua` 从 `lua/paddle/nn/layers/activation.lua` 的 argrule schema 自动生成。**不要手改** —— 改 API 请改源码再重跑生成器。

`paddle.nn.ReLU{  }`

**参数**

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|

## 代码示例

```lua
-- Example: paddle.nn.ReLU
local paddle = require "paddle"
local nn = paddle.nn

local x = paddle.full{ {2, 3}, -1.0 }   -- all -1 (ReLU turns negatives into 0)
local y = nn.ReLU{}(x)                   -- no-arg construction, instance called directly
print(y:shape())                         -- paddle.Size([2, 3])
print(y:item(1))                         -- 0.0

-- equivalent functional form: paddle.nn.functional.relu{ x }
```

