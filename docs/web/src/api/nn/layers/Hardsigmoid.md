# paddle.nn.Hardsigmoid

> 由 `tools/gen/gen_api_docs.lua` 从 `lua/paddle/nn/layers/activation.lua` 的 argrule schema 自动生成。**不要手改** —— 改 API 请改源码再重跑生成器。

`paddle.nn.Hardsigmoid{  }`

**参数**

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|

## 代码示例

```lua
-- Example: paddle.nn.Hardsigmoid
local paddle = require "paddle"
local nn = paddle.nn

local layer = nn.Hardsigmoid{}           -- 无参构造(默认参数)
local x = paddle.full{ {2, 2}, 1.0 }   -- 正数输入,避开 log/sqrt 类域问题
local y = layer(x)
print(y:shape())                        -- {2, 2}
```

