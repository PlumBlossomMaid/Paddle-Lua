# paddle.vision.datasets.MNIST

> 由 `tools/gen/gen_api_docs.lua` 从 `lua/paddle/vision/datasets/mnist.lua` 的 argrule schema 自动生成。**不要手改** —— 改 API 请改源码再重跑生成器。

`paddle.vision.datasets.MNIST{ [mode], [image_path], [label_path], [transform], [download] }`

**参数**

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|
| `mode` | `string` |  | `"train"` | 'train' or 'test' |
| `image_path` | `string` |  | `` | path to the (gz) image file; nil = download to cache |
| `label_path` | `string` |  | `` | path to the (gz) label file; nil = download to cache |
| `transform` | `table` |  | `` | callable applied to x in get(i) (default collate entry) |
| `download` | `table` |  | `utils.download"` | injectable download fn (testing); default = utils.download |

## 代码示例

```lua
-- Example: paddle.vision.datasets.MNIST
local paddle = require "paddle"

-- reads only when local data exists; if missing, omitting image_path/label_path downloads automatically
local img = "build-test/mnist-data/train-images-idx3-ubyte.gz"
local lbl = "build-test/mnist-data/train-labels-idx1-ubyte.gz"
if not io.open(img, "rb") then
  print("skip: MNIST data not present (drop image_path to auto-download)")
  return
end

local ds = paddle.vision.datasets.MNIST{ mode = "train", image_path = img, label_path = lbl }
print(#ds)                    -- 60000
local x, y = ds[1]            -- insight.Array [28,28] + 1-based label(C4)
```

