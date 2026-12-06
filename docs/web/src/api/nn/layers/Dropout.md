# paddle.nn.Dropout

> 由 `tools/gen/gen_api_docs.lua` 从 `lua/paddle/nn/layers/common.lua` 的 argrule schema 自动生成。**不要手改** —— 改 API 请改源码再重跑生成器。

`paddle.nn.Dropout{ [p], [axis], [mode], [inplace], [name] }`

**参数**

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|
| `p` | `number` |  | `0.5` | zero-out probability (common.py:821) |
| `axis` | `any` |  | `` | dropout_nd axes; nil = element-wise |
| `mode` | `string` |  | `"upscale_in_train"` | 'upscale_in_train' \| 'downscale_in_infer' (common.py:824) |
| `inplace` | `boolean` |  | `false` | in-place variant (functional raises, generator M2) |
| `name` | `Optional { string }` |  | `` | optional layer name |

## 代码示例

```lua
-- Example: paddle.nn.Dropout
local paddle = require "paddle"
local nn = paddle.nn

local layer = nn.Dropout{ p = 0.0 }   -- p=0: no zeroing (deterministic example)
local x = paddle.ones{ 2, 3 }
print(layer(x):shape())                -- paddle.Size({2, 3})
```

