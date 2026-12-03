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
