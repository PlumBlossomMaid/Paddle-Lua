-- Example: paddle.vision.datasets.MNIST
local paddle = require "paddle"

-- 本地数据存在才读;不存在时省略 image_path/label_path 会自动下载
local img = "build-test/mnist-data/train-images-idx3-ubyte.gz"
local lbl = "build-test/mnist-data/train-labels-idx1-ubyte.gz"
if not io.open(img, "rb") then
  print("skip: MNIST data not present (drop image_path to auto-download)")
  return
end

local ds = paddle.vision.datasets.MNIST{ mode = "train", image_path = img, label_path = lbl }
print(#ds)                    -- 60000
local x, y = ds[1]            -- insight.Array [28,28] + 1-based label(C4)
