# paddle.utils.download

> 由 `tools/gen/gen_api_docs.lua` 从 `lua/paddle/utils/download.lua` 的 argrule schema 自动生成。**不要手改** —— 改 API 请改源码再重跑生成器。

`paddle.utils.download( url, path, [md5] )`

**参数**

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|
| `url` | `string` | ✓ | `` | remote URL (http/https) |
| `path` | `string` | ✓ | `` | local file path to write |
| `md5` | `string` |  | `` | expected MD5 hex; nil skips verification |

## 代码示例

```lua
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
```

