# paddle.nn.Sequential

> 由 `tools/gen/gen_api_docs.lua` 从 `lua/paddle/nn/containers.lua` 的 argrule schema 自动生成。**不要手改** —— 改 API 请改源码再重跑生成器。

`paddle.nn.Sequential{  }`

**参数**

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|

## 代码示例

```lua
-- Example: paddle.nn.Sequential
-- 位置构造:按顺序传入层(forward 依次执行),不用 add。
local paddle = require "paddle"
local nn = paddle.nn

local net = nn.Sequential{
  nn.Linear{ in_features = 4, out_features = 8 },
  nn.ReLU{},
  nn.Linear{ in_features = 8, out_features = 2 },
}

local x = paddle.ones{ 2, 4 }
print(net(x):shape())                   -- {2, 2}
```

