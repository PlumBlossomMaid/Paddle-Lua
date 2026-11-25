# paddle.utils.cpp_extension.load

> 由 `tools/gen/gen_api_docs.lua` 从 `lua/paddle/utils/cpp_extension.lua` 的 argrule schema 自动生成。**不要手改** —— 改 API 请改源码再重跑生成器。

`paddle.utils.cpp_extension.load( name, sources, [extra_cxx_cflags], [verbose], ? )`

**参数**

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|
| `name` | `argrule_mod.string` | ✓ | `` | shared library base name (no extension) |
| `sources` | `argrule_mod.List { argrule_mod.string }` | ✓ | `` | C++/CUDA source files of the custom op (.cc/.cpp/.cu) |
| `extra_cxx_cflags` | `argrule_mod.List { argrule_mod.string }` |  | `` | extra compiler flags appended after the baselines |
| `verbose` | `argrule_mod.boolean` |  | `false` | stream the compiler command and log |
| `?` | `any` | ✓ | `` |  |

