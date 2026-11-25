-- Example: paddle.utils.download
local paddle = require "paddle"

-- 守卫:示例默认不联网;设 PADDLE_DOCEX_NET=1 才真实下载
if not os.getenv("PADDLE_DOCEX_NET") then
  print("skip: network example (set PADDLE_DOCEX_NET=1 to run)")
  return
end

local path = paddle.utils.download{
  url = "https://dataset.bj.bcebos.com/mnist/train-images-idx3-ubyte.gz",
  path = "build-test/docex-download.bin",
  -- md5 = "...",  -- 可选校验
}
print(path)   -- 已存在且校验通过时直接返回缓存路径
