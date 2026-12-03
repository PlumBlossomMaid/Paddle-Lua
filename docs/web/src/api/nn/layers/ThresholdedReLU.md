# paddle.nn.ThresholdedReLU

> 由 `tools/gen/gen_api_docs.lua` 从 `lua/paddle/nn/layers/activation.lua` 的 argrule schema 自动生成。**不要手改** —— 改 API 请改源码再重跑生成器。

`paddle.nn.ThresholdedReLU{  }`

**参数**

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|

## 代码示例

```lua
-- Example: paddle.nn.ThresholdedReLU
local paddle = require "paddle"
local nn = paddle.nn

local layer = nn.ThresholdedReLU{}           -- no-arg construction (default params)
local x = paddle.full{ {2, 2}, 1.0 }   -- positive input, avoids log/sqrt domain issues
local y = layer(x)
print(y:shape())                        -- paddle.Size([2, 2])
```

