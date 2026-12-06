# paddle.nn.Softmax2D

> 由 `tools/gen/gen_api_docs.lua` 从 `lua/paddle/nn/layers/activation.lua` 的 argrule schema 自动生成。**不要手改** —— 改 API 请改源码再重跑生成器。

`paddle.nn.Softmax2D{  }`

**参数**

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|

## 代码示例

```lua
-- Example: paddle.nn.Softmax2D
local paddle = require "paddle"
local nn = paddle.nn

local layer = nn.Softmax2D{}             -- along the channel dim (4-D input)
local x = paddle.full{ {1, 2, 2, 2}, 1.0 }
print(layer(x):shape())                  -- paddle.Size({1, 2, 2, 2})
```

