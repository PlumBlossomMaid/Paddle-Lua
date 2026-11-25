# paddle.vision.datasets.Cifar10

> 由 `tools/gen/gen_api_docs.lua` 从 `lua/paddle/vision/datasets/cifar10.lua` 的 argrule schema 自动生成。**不要手改** —— 改 API 请改源码再重跑生成器。

`paddle.vision.datasets.Cifar10{ [mode], [data_file], [transform], [download] }`

**参数**

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|
| `mode` | `string` |  | `"train"` | 'train' (50000) or 'test' (10000) |
| `data_file` | `string` |  | `` | path to the tar.gz archive; nil = download to cache |
| `transform` | `table` |  | `` | callable applied to x in get(i) |
| `download` | `table` |  | `utils.download"` | injectable download fn (testing); default = utils.download |

## 代码示例

```lua
-- Example: paddle.vision.datasets.Cifar10
local paddle = require "paddle"

local tar = "build-test/cifar-10-python.tar.gz"
if not io.open(tar, "rb") then
  print("skip: Cifar10 data not present (drop data_file to auto-download)")
  return
end

local ds = paddle.vision.datasets.Cifar10{ data_file = tar, mode = "train" }
print(#ds)                    -- 50000
local x, y = ds[1]            -- insight.Array [32,32,3] + 1-based label(C4)
```

