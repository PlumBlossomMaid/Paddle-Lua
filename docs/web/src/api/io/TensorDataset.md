# paddle.io.TensorDataset

> 由 `tools/gen/gen_api_docs.lua` 从 `lua/paddle/io.lua` 的 argrule schema 自动生成。**不要手改** —— 改 API 请改源码再重跑生成器。

`paddle.io.TensorDataset{ tensors }`

**参数**

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|
| `tensors` | `table` | ✓ | `` | list/pl.List of Tensors, same 1st-dim size |

## get

`paddle.io.TensorDataset:get( i )`

**参数**

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|
| `i` | `number` | ✓ | `` | 1-based sample index |

## len

`paddle.io.TensorDataset:len(  )`

**参数**

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|

## 代码示例

```lua
-- Example: paddle.io.TensorDataset
local paddle = require "paddle"
local io = paddle.io

local x = paddle.ones{ 4, 2 }      -- features
local y = paddle.ones{ 4 }         -- labels (same size as the first dim)
local ds = io.TensorDataset{ tensors = { x, y } }
print(#ds)                          -- 4
```

