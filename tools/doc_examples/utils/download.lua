-- Example: paddle.utils.download
local paddle = require "paddle"

-- guard: examples do not go online by default; set PADDLE_DOCEX_NET=1 to really download
if not os.getenv("PADDLE_DOCEX_NET") then
  print("skip: network example (set PADDLE_DOCEX_NET=1 to run)")
  return
end

local path = paddle.utils.download{
  url = "https://dataset.bj.bcebos.com/mnist/train-images-idx3-ubyte.gz",
  path = "build-test/docex-download.bin",
  -- md5 = "...",  -- optional verification
}
print(path)   -- returns the cached path directly if it exists and verifies
