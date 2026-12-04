# paddle.io.ConcatDataset

> 由 `tools/gen/gen_api_docs.lua` 从 `lua/paddle/io.lua` 的 argrule schema 自动生成。**不要手改** —— 改 API 请改源码再重跑生成器。

`paddle.io.ConcatDataset{ datasets }`

**参数**

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|
| `datasets` | `table` | ✓ | `` | list/pl.List of Dataset (no IterableDataset) |

## len

`paddle.io.ConcatDataset:len(  )`

**参数**

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|

## get

`paddle.io.ConcatDataset:get( i )`

**参数**

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|
| `i` | `number` | ✓ | `` | 1-based sample index |

## 代码示例

```lua
-- Example: paddle.io.ConcatDataset
local paddle = require "paddle"
local io = paddle.io

local x1 = paddle.ones{ 2, 2 }
local x2 = paddle.ones{ 3, 2 }
local d1 = io.TensorDataset{ tensors = { x1 } }
local d2 = io.TensorDataset{ tensors = { x2 } }
local ds = io.ConcatDataset{ datasets = { d1, d2 } }
print(#ds)                               -- 5
```

