# paddle.save / paddle.load

模型与张量的持久化。表调用形态(一张参数表):

```lua
paddle.save{ obj = tensor, path = "x.pt", overwrite = true }
local t = paddle.load{ path = "x.pt" }
```

## save

`paddle.save{ obj, path, [overwrite] }`

| 参数 | 类型 | 默认 | 说明 |
|---|---|---|---|
| `obj` | Tensor / table | 必填 | 单个 Tensor(M1);state_dict / 嵌套表走 lua-pickle(P9) |
| `path` | string | 必填 | 输出路径 |
| `overwrite` | boolean | `true` | 覆盖已存在文件 |

单 Tensor 用 **Paddle 自己的 SaveTensor 线格式**(D19):与 Python
`paddle.save` 的产物互通,重存字节一致。

## load

`paddle.load{ path }` → Tensor / table

单 Tensor 直接读回(LoadTensor);`.pdparams`(pickle)文件经
[lua-pickle](https://github.com/PlumBlossomMaid/lua-pickle) 解(P9 起)。

## 示例

```lua
local paddle = require "paddle"

local x = paddle.ones{ 4, 4 }
paddle.save{ obj = x, path = "t.pt" }

local y = paddle.load{ path = "t.pt" }
print(y:shape())   -- paddle.Size({4, 4})
```

## nn.Layer 的权重

```lua
-- 存/取整个网络的权重(state_dict)
paddle.save{ obj = net:state_dict(), path = "net.pdparams" }
net:set_state_dict(paddle.load{ path = "net.pdparams" })
```

> 📌 预训练权重(`resnet18{ pretrained = true }`)内部就是这条链:
> 下载 `.pdparams` → lua-pickle 解 → `set_state_dict`。
