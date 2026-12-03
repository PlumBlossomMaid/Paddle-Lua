# paddle.nn.LayerDict

> 由 `tools/gen/gen_api_docs.lua` 从 `lua/paddle/nn/containers.lua` 的 argrule schema 自动生成。**不要手改** —— 改 API 请改源码再重跑生成器。

`paddle.nn.LayerDict{  }`

**参数**

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|

## update

`paddle.nn.LayerDict:update( container, key, sublayer )`

**参数**

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|
| `container` | `Layer` | ✓ | `` | the LayerDict itself |
| `key` | `string` | ✓ | `` |  |
| `sublayer` | `LayerContract` | ✓ | `` |  |

## 代码示例

```lua
-- Example: paddle.nn.LayerDict
local paddle = require "paddle"
local nn = paddle.nn

local md = nn.LayerDict{}
md["act"] = nn.ReLU{}                    -- register a sublayer by name
print(md:len())                          -- 1
```

