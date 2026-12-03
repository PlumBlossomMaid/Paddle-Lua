# paddle.nn.LayerList

> 由 `tools/gen/gen_api_docs.lua` 从 `lua/paddle/nn/containers.lua` 的 argrule schema 自动生成。**不要手改** —— 改 API 请改源码再重跑生成器。

`paddle.nn.LayerList{  }`

**参数**

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|

## append

`paddle.nn.LayerList:append( container, sublayer )`

**参数**

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|
| `container` | `Layer` | ✓ | `` | the LayerList itself |
| `sublayer` | `LayerContract` | ✓ | `` |  |

## insert

`paddle.nn.LayerList:insert( container, index, sublayer )`

**参数**

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|
| `container` | `Layer` | ✓ | `` | the LayerList itself |
| `index` | `number` | ✓ | `` |  |
| `sublayer` | `LayerContract` | ✓ | `` |  |

## extend

`paddle.nn.LayerList:extend( container, sublayers )`

**参数**

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|
| `container` | `Layer` | ✓ | `` | the LayerList itself |
| `sublayers` | `list` | ✓ | `` |  |

## 代码示例

```lua
-- Example: paddle.nn.LayerList
local paddle = require "paddle"
local nn = paddle.nn

local ml = nn.LayerList{}
ml:append(nn.ReLU{})
ml:append(nn.Sigmoid{})
print(ml:len())                          -- 2 (inherits Layer; use ml:len()/ml:iter(), not ipairs)
```

