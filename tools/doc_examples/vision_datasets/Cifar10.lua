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
