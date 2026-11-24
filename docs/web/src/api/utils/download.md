# paddle.utils.download

> 由 `tools/gen/gen_api_docs.lua` 从 `lua/paddle/utils/download.lua` 的 argrule schema 自动生成。**不要手改** —— 改 API 请改源码再重跑生成器。

## paddle.download

`paddle.download( url, path, [md5] )`

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|
| `url` | `string` | ✓ | `` | remote URL (http/https) |
| `path` | `string` | ✓ | `` | local file path to write |
| `md5` | `string` |  | `` | expected MD5 hex; nil skips verification |

