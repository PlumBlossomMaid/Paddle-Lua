# 安装

> ⚠️ 项目当前处于**开发阶段**(已过 M0/M1/M2,三仓库生态初成),尚未发布正式
> rock。可从源码构建;正式发布后将支持 `luarocks install paddle`。

## 依赖

| 依赖 | 必需性 | 用途 |
|---|---|---|
| Lua 5.1 / 5.2 / 5.3 / 5.4 / LuaJIT | 必需 | 运行时(不支持 Lua 5.5) |
| PaddlePaddle C++ 库(libpaddle) | 必需 | 由本项目的**无 Python 构建**产出(`WITH_PYTHON=OFF` + `ON_INFER=OFF`),不随 rock 打包 |
| [Lanes](https://luarocks.org/modules/benoitgerard/lanes) | 必需 | 多 worker DataLoader(D8) |
| [Penlight](https://luarocks.org/modules/tieske/penlight) | 必需 | 类系统 `pl.class` / `pl.List` 基座(D25/D34) |
| [argrule](https://github.com/PlumBlossomMaid/argrule) | 必需 | 参数签名层(D31) |
| Insight7 | 软必需 | numpy 替身;仅 `paddle.vision.transforms` 在 Insight 层懒加载,缺失时报可操作的错误(`paddle.from_insight` 互转仍是契约面,未落地) |

**不需要 Python**——发布产物里没有任何 `.py`,链接库里没有 `libpython`。

## 从源码构建

```bash
git clone https://github.com/PlumBlossomMaid/Paddle-Lua.git
cd Paddle-Lua
luarocks make rockspecs/paddle-lua-scm-1.rockspec
```

前置:本机需已有 libpaddle(无 Python 构建产物),构建脚本通过环境变量
`PADDLE_ROOT` 定位 Paddle 源码树。

## 验证

```lua
local paddle = require "paddle"
print(paddle._version)
local x = paddle.zeros{2, 3}
print(x:shape())    -- paddle.Size([2, 3])
```

## 构建 libpaddle(无 Python)

M0 已验证 Paddle 的 `WITH_PYTHON=OFF` + `ON_INFER=OFF` 训练态构建可行
(见仓库 `docs/migration/process/` 的 M0_REPORT)。简要步骤:

```bash
git clone https://github.com/PaddlePaddle/Paddle.git
cd Paddle && mkdir build && cd build
cmake .. -DWITH_PYTHON=OFF -DON_INFER=OFF -DCMAKE_BUILD_TYPE=Release
cmake --build . --target paddle_lib -j
```

> ⚠️ 该组合上游从未在 CI 里跑过,个别平台需要打补丁;补丁归档在本仓库
> `patches/paddle/`,应用方式见其 README。
