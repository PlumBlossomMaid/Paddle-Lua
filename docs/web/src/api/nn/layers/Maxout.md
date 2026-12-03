# paddle.nn.Maxout

> 由 `tools/gen/gen_api_docs.lua` 从 `lua/paddle/nn/layers/activation.lua` 的 argrule schema 自动生成。**不要手改** —— 改 API 请改源码再重跑生成器。

`paddle.nn.Maxout{  }`

**参数**

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|

## 代码示例

```lua
-- Example: paddle.nn.Maxout
local paddle = require "paddle"
local nn = paddle.nn

local layer = nn.Maxout{ groups = 2 }    -- groups required; axis defaults to 2 (1-based)
local x = paddle.full{ {1, 4, 2, 2}, 1.0 }
print(layer(x):shape())                  -- paddle.Size([1, 2, 2, 2])
```

