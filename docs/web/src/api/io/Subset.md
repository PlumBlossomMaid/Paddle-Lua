# paddle.io.Subset

> 由 `tools/gen/gen_api_docs.lua` 从 `lua/paddle/io.lua` 的 argrule schema 自动生成。**不要手改** —— 改 API 请改源码再重跑生成器。

`paddle.io.Subset{ dataset, indices }`

**参数**

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|
| `dataset` | `Dataset` | ✓ | `` | the whole Dataset |
| `indices` | `table` | ✓ | `` | list/pl.List of 1-based indices into the whole set |

## get

`paddle.io.Subset:get( i )`

**参数**

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|
| `i` | `number` | ✓ | `` | 1-based sample index within the subset |

## len

`paddle.io.Subset:len(  )`

**参数**

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|

## 代码示例

```lua
-- Example: paddle.io.Subset
local paddle = require "paddle"
local io = paddle.io

local x = paddle.ones{ 8, 2 }
local ds = io.TensorDataset{ tensors = { x } }
-- indices are 1-based (C4)
local sub = io.Subset{ dataset = ds, indices = { 1, 3, 5 } }
print(#sub)                          -- 3
```

