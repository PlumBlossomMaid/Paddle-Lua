# P16 · cpp_extension(自定义算子)

| | |
|---|---|
| 阶段 | P16 |
| 类别 | 部分直抄(**只有 1/3 能抄**) |
| 开工条件 | P4 完工 |
| 预估 | 2 周 |

---

## 1. 做什么 / 不做什么

**做:** 让用户能写一个 `.cc` / `.cu`,编译成动态库,在 Lua 里加载并当算子用。

**不做:** 不做 setuptools 那一套。见 §2 的翻案说明。

---

## 2. 上游有什么可以用 —— 以及一次翻案

> ⚠️ **翻案记录(`process/decisions.md` R10):**
> 曾判断"cpp_extension 似乎可以直接抄"。
> 实际读完 `python/paddle/utils/cpp_extension/` 全部 3712 行后,结论是**只有约 1/3 能抄**。

| 部分 | 行数(约) | 能否抄 |
|---|---|---|
| 工具链探测(找 nvcc / MSVC / gcc、版本匹配、ABI flag) | 800 | ✅ **语义直抄** |
| `cpp_extension.py` 主体 | 1400 | ❌ **整块作废** |
| 算子加载与包装生成 | 500 | ⚠️ 语义可抄,但产物要改成 Lua |
| 其它工具 | 1000 | 部分 |

**为什么那 1400 行整块作废:**

`python/paddle/utils/cpp_extension/cpp_extension.py:32-35` 从 setuptools/distutils
import 了 `easy_install`、`build_ext`、`build`、`install`,
并**继承它们**。这个文件本身就是一个 **setuptools 插件** ——
它的存在意义是让 `python setup.py install` 能编 CUDA。

我们没有 setuptools,也不需要它。**这部分不是"翻译困难",是"根本不适用"。**

**能用的 C++ 侧接口:**

| 出处 | 内容 |
|---|---|
| `paddle/fluid/framework/custom_operator.h:316` | `LoadOpMetaInfoAndRegisterOp(const std::string& dso_name)` |

**一个函数,把 dso 里注册的算子挂进 Paddle 的算子表。** 这是整条路径的核心。

---

## 3. 设计

### 3.1 用户体验

```lua
local ops = paddle.utils.cpp_extension.load{
  name    = "my_relu",
  sources = { "my_relu.cc", "my_relu.cu" },
  extra_cuda_cflags = { "-O3" },
}

local y = ops.my_relu(x)
```

**用户写的 `.cc` 与 Python 版完全一样** —— 用 `PD_BUILD_OP` 宏。
这一点很重要:**已有的 Paddle 自定义算子代码可以零改动在 Lua 下用**。

### 3.2 流程

```
load{...}
  ├─ 1. 探测工具链           ← 语义抄自 Python 版那 800 行
  ├─ 2. 算 sources 的哈希    ← 缓存,避免重复编译
  ├─ 3. 若缓存未命中,调 nvcc/cc 编译成 .so/.dll
  ├─ 4. pd_load_op_meta_info(dso_path)
  │        └─ LoadOpMetaInfoAndRegisterOp
  ├─ 5. 查询新注册的算子名与签名
  └─ 6. 生成 Lua wrapper 表并返回
```

**第 5 步依赖 `OpProtoHolder` 链** —— 这是 Q-07,M0 第 15 项。
若该链在 `WITH_PYTHON=OFF` 下不可用,退路是**要求用户在 `load` 里显式声明签名**:

```lua
paddle.utils.cpp_extension.load{
  name = "my_relu", sources = {...},
  ops = { my_relu = { inputs = {"X"}, outputs = {"Out"} } },  -- 退路:手工声明
}
```

### 3.3 缓存

编译一次 CUDA 算子可能要几十秒。缓存键 = 源文件哈希 + 编译参数 + Paddle 版本 + 编译器版本。
**Paddle 版本必须在键里** —— 换了 Paddle 版本,旧的 .so 可能 ABI 不兼容,
加载时不是报错而是崩溃。

### 3.4 JIT 编译还是预编译

Python 版提供两条路:`setup()`(预编译)和 `load()`(JIT 编译)。
**我们只做 `load()`。** 预编译那条路的价值全部在于 setuptools 生态,
而我们没有那个生态。用户要预编译就自己写 CMake,我们提供
`paddle.utils.cpp_extension.get_include_paths()` / `get_link_flags()` 供他调用。

---

## 4. 已知的坑

**① 编译器必须与 `libpaddle` 一致。** C++ ABI 不兼容会导致加载后崩溃,
而且崩得毫无线索。**`load()` 应该主动检查并拒绝**,而不是让用户去调试段错误。

**② Windows 上找 MSVC 比 Linux 上找 gcc 麻烦得多。** Python 版靠 distutils 的
`msvc` 模块做这件事,我们没有。要自己读注册表或调 `vswhere.exe`。
**这是那 800 行"可抄"部分里最贵的一块。**

**③ `PD_BUILD_OP` 注册的算子如何参与自动微分?** 用户要同时写前向和反向,
用 `.SetBackwardOp(...)`。这部分是 C++ 侧的既有机制,我们不用管 ——
但**文档要写清楚,不然用户会以为 Lua 侧要做什么**。

**④ 别把生成的 wrapper 缓存到磁盘。** 它很小,每次生成即可。
缓存两层(so 和 wrapper)会出现版本不同步的诡异问题。

---

## 5. 验收

- [x] 一个自定义 relu 算子(CPU),`load()` 后前向正确
      —— **2026-11-02 `smoke_cpp_extension.lua` PASS**(relu(-1)=0 / relu(0.5)=0.5 逐字节;
      另 custom_simple_slice 位置/具名 attrs 双形态)
- [x] 同一个算子的反向正确,能参与 `backward()`
      —— **2026-11-02 `smoke_custom_backward.lua` PASS**(官方 custom_linear_op.cc 源码零改动,
      `paddle.autograd.grad` 反向 gX/gW/gB 与手算一致;`pd_custom_op_eager_run`)
- [x] CUDA 版本同上(前向 + 反向)
      —— **2026-11-28 `custom_gpu_smoke.lua` PASS**:官方 demo_ci
      `custom_relu_op.cc` + `custom_relu_op.cu` **零改动**,nvcc 12.9(`-arch=sm_61`)
      经 `load{}` 编译进同一 DLL;前向 `relu_gpu(-1)=0` / `relu_gpu(0.5)=0.5` 且落在
      `gpu:0`(kernel 派发按输入 place),eager 反向 `paddle.autograd.grad` 得
      grad 0/1 与手算一致。**两个实测踩坑**:① 含空格路径(CUDA 在 `C:\Program Files\...`)
      的 `-I` 与 `cudart.lib` 必须加引号 —— 否则 nvcc 报 "single input file required"、
      cl 把路径碎片当源文件;② **nvcc 12.x 与 MSVC 14.52(VS 18 默认)不兼容**,
      `cudafe++` 直接 0xC0000005 —— 用 `-vcvars_ver=14.44`(v143 side-by-side,与
      GPU `paddle_core.dll` 同一工具集;`PADDLE_VCVARS_TOOLSET` 环境变量),`CUDA_PATH`
      钉 12.9(机器上还有 12.6,`where nvcc` 会先命中它)。运行配方 =
      `.qwen/tmp/run_custom_gpu_smoke.bat`(PADDLE_BUILD_DIR=Paddle build-cuda,
      PADDLE_LUA_BUILD=build-test-cuda)
- [x] 第二次 `load()` 命中缓存,耗时 < 100ms
      —— **2026-11-02 smoke 断言**(sources 哈希缓存,命中直接复用 DLL 不重编)
- [x] 改一行源码后 `load()`,缓存正确失效
      —— **2026-11-02 `smoke_cpp_extension.lua` 断言**(同一 throwaway scale op 的常数 2.0f→3.0f,
      改一行后重新编译:DLL 路径变 + 行为变 + 从未加载的 stale DLL 被清理;
      注意:已被本进程 LoadLibrary 的 DLL 在 Windows 上无法删除——FILE_SHARE 无 DELETE,stale 断言只针对未加载产物)
- [x] 用不匹配的编译器构建的 .so,`load()` 时**报错而不是崩溃**
      —— **2026-11-02 双防线**:① **缓存键含编译器标识**(vcvars 路径),换编译器自动重编,
      杜绝跨工具链复用缓存;② **load 前 ABI 校验**:读产物 DLL 的 PE `MajorLinkerVersion`
      (MSVC link.exe=14 / MinGW ld=2,偏移 = e_lfanew+26),与宿主 `paddle_core.dll` 对比,
      家族不同 → 可操作 Lua error(`linker major` 提示),不交给 LoadLibrary
      (smoke:patch 副本 14→2 后 `_check_abi` 拒绝;未 patch 原样通过)
- [x] Python 版 Paddle 的自定义算子示例代码零改动可用
      —— **2026-11-02**:custom_relu / custom_simple_slice / custom_linear 三个官方例子全部零改动
- [x] double grad(§6 遗留:double-grad map)
      —— **2026-11-28 `custom_double_grad_smoke.lua` PASS(3 断言)**:官方
      `test/custom_op/custom_tanh_op.cc` 零改动(含 `PD_BUILD_DOUBLE_GRAD_OP`)。
      一阶 `grad{y,x,create_graph=true}` = 1−y² = 0.7864477;二阶对一阶结果再求导
      = d²y/dx² = −2y(1−y²) = **−0.726862**(f32)。机制:我们执行器用的是**上游
      `egr::RunCustomOpNode`**,double-grad 的槽表 `ConstructFwdAndBwdMap` 在
      `RunCustomOpNode::run` 内部(311 行)自动构造并派 `RunCustomOpDoubleGradNode`
      -> `run_custom_op_impl(vec_map[2])` 跑二阶 kernel —— **C ABI 侧无需额外补 map**,
      之前记的"在 C ABI 侧补齐"作废;唯一要求 = `paddle.autograd.grad` 的
      `create_graph=true` 能建二阶图(已支持)。
- [ ] Linux 与 Windows 各验一遍 —— 未做(本机仅 Windows;Lua 侧已按平台分支)

---

## 6. 未解问题

- ~~Q-07 `WITH_PYTHON=OFF` 下 `OpProtoHolder` 链是否存活(M0 第 15 项)~~
  已关闭(T-M0-15):签名查询走 `OpMetaInfoHelper::GetInputs/GetOutputs/GetAttrs`(op_meta_info.h:1080-1084),
  no-Python 下可直接查,无需手工声明
- ~~eager 反向的 double-grad map(`ConstructFwdAndBwdMap` custom_operator_node.cc:28)
  —— 留待有 double-grad op 的冒烟出现时在 C ABI 侧补齐~~
  **已关闭(2026-11-28)**:官方 custom_tanh(带 `PD_BUILD_DOUBLE_GRAD_OP`)经
  `create_graph=true` 两阶求导与手算一致 —— 槽表构造是**上游
  `RunCustomOpNode::run` 内部自动做**的(custom_operator_node.cc:311),
  我们复用上游节点,C ABI 侧不需要任何补丁;见 §5 验收记录
