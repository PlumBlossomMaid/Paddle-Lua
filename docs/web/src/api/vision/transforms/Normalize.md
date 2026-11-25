# paddle.vision.transforms.Normalize

> 由 `tools/gen/gen_api_docs.lua` 从 `lua/paddle/vision/transforms/init.lua` 的 argrule schema 自动生成。**不要手改** —— 改 API 请改源码再重跑生成器。

`paddle.vision.transforms.Normalize{ mean, std, [data_format] }`

**参数**

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|
| `mean` | `Union{ number, table }` | ✓ | `` | mean per channel (scalar = same for all, expanded to 3) |
| `std` | `Union{ number, table }` | ✓ | `` | std per channel (scalar = same for all, expanded to 3) |
| `data_format` | `string` |  | `"CHW"` | 'CHW' (default) or 'HWC' |

