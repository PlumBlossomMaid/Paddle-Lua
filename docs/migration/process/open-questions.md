# OPEN_QUESTIONS.md · 未解问题

> 卡住时写这里,开工时扫一眼。
> 格式:**现象 / 已排查 / 需要什么才能继续 / 影响哪个任务**
> 解决后移到"已关闭",**不要删除** —— 后来者需要知道这条为什么不再是问题。

---

## 1. 开放中

### Q-01 · `WITH_PYTHON=OFF` + `ON_INFER=OFF` 是否被上游支持过

| | |
|---|---|
| 现象 | `cmake/configure.cmake:15` 有 `-DPADDLE_NO_PYTHON`,但守卫是 `(NOT WITH_PYTHON) AND ON_INFER` |
| 推断 | 上游预期的"无 Python"场景**是推理**;训练态无 Python 可能从未被编译过 |
| 需要 | 实际跑一次 T-M0-01 |
| 影响 | **全部**。项目级生死判定 |

### Q-02 · Lanes 的 `__lanesclone` 可用性与签名

| | |
|---|---|
| 现象 | 已决定用 sol2 usertype + `__lanesclone` 传 Tensor(D-R17),但该元方法在哪个 Lanes 版本引入、签名如何,未核实 |
| 已排查 | deep userdata 路线已调研并**主动放弃** —— `paddle::Tensor` 自带 `shared_ptr` 原子计数,不需要第二套 |
| 需要 | 拉目标版本 tag,确认 `__lanesclone` 存在与签名;确认 Lanes 不会对 userdata 做按位 memcpy |
| 影响 | T-M0-04 / T-M0-05 / P13。**不通过则走句柄表退路,多线程 DataLoader 依然成立** |

### Q-03 · Lanes 是否有 `on_state_create` 类钩子

| | |
|---|---|
| 现象 | 每个 lane 需初始化 Paddle tracer(`g_current_tracer` 初值 `nullptr`),但 Lanes 不知道 Paddle 存在 |
| 需要 | 查 Lanes 文档/源码确认钩子存在;不存在则需另找注入点 |
| 影响 | T-M0-06 / DataLoader 多 worker |

### Q-04 · `AttributeMap` 在 C++ 侧手工构造的难度

| | |
|---|---|
| 现象 | Python 侧靠 pybind 的 dict→AttributeMap 转换喂 `run_program_ad_func`;我们要在 C ABI 里手工构造 |
| 需要 | 读 `framework::AttributeMap` 定义 + 看 `eager_custom_python_api.h:136` 附近怎么组装的 |
| 影响 | T-M0-18 / 静态图嵌动态图路径(M3) |

### Q-05 · `x["::-1"]` 是否零拷贝

| | |
|---|---|
| 现象 | Insight7 的 `Array` 直接改 strides;Paddle 走 `strided_slice` 算子,是否 view 取决于 `FLAGS_use_stride_kernel` |
| 需要 | T-M0-14 |
| 影响 | 性能承诺;不通不致命(退回 `flip` + 拷贝语义) |

### Q-06 · `SaveTensor`/`LoadTensor` 的文件格式是否跨版本稳定

| | |
|---|---|
| 现象 | 它是 `framework/io/save_load_tensor.h` 的内部工具,没有公开的格式规范 |
| 风险 | 若格式随 Paddle 版本变,不适合做默认存档格式 |
| 需要 | T-M0-19;必要时改用 safetensors |
| 影响 | D19 / T-M1-15 |

### Q-07 · `OpProtoHolder` 链在 `WITH_PYTHON=OFF` 下是否还活着

| | |
|---|---|
| 现象 | `cpp_extension` 的 `parse_op_info` 走旧 fluid 静态图算子表 |
| 影响 | `cpp_extension` 可行性(M3);不通则整块延到 M3+ |

---

### Q-08 · HTTP 下载 / 解压 / 图像解码的来源

| | |
|---|---|
| 现象 | `paddle.dataset` / `paddle.vision` 需要下载、解压、解码 JPEG;Lua 无标准库支持 |
| ~~原退路~~ | ~~调外部 `curl`;v1 只支持二进制原始格式数据集~~ —— **这两条退路是"不引入新的强制 C 依赖"逼出来的,该规则已于 2026-08-03 取消(R23)** |
| 现在的选项 | ① 我们自己那个已链着 libpaddle 的 `.so` 顺手导出(边际成本 ≈ 0,优先);② 引入 `luasocket` + `luasec`(HTTP+TLS)、图像解码库 —— 现在**允许**,但要按 `AGENTS.md` §9.1 给出 5 Lua × 3 OS 的覆盖证据与降级路径 |
| 需要 | 先查 Paddle C++ 侧有没有现成的(方案 ①);没有就按 ② 选库并核实 rock 覆盖 |
| 影响 | P12 的工期。**风险已大幅下降** —— 原本的"做不了"变成了"选哪条路" |

### Q-09 · `pir::Program` 的构造 API

| | |
|---|---|
| 现象 | P15 要在 C++ 侧手工组装图,但具体构造接口尚未调研 |
| 需要 | P15 开工前做一次专门调研,结论回填 `plan/modules/15-to-static.md` §2 |
| 影响 | P15。**在调研完成前,`15-to-static.md` §3.2 是纸面推测** |

### Q-10 · 可绑定的集合通信 C++ 接口清单

| | |
|---|---|
| 现象 | `plan/modules/17-distributed.md` §4 的设计是纸面推测,未核实上游可绑定接口 |
| 需要 | 调研 `paddle/fluid/distributed/collective/` |
| 影响 | P17。但因该阶段本就无法验收,优先级低 |

### Q-13 · 能否为 `insight::Array` 实现 `phi::TensorBase` 子类以做零拷贝

| | |
|---|---|
| 现象 | `paddle::Tensor` 的可用构造是 `Tensor(std::shared_ptr<phi::TensorBase>, const std::string&)`(`paddle/phi/api/include/tensor.h:142`)。要零拷贝接管 `insight::Array` 的缓冲,需要一个持有该 `Array` 引用的 `TensorBase` 子类,否则 Array 先析构会悬垂 |
| 已知 | Insight7 侧接口齐全:`data()` `array.h:134-135`、`shape()` `:109`、`dtype()` `:112`、`place()` `:115`、视图构造 `:84` |
| 需要 | 核实 `phi::TensorBase` 是否是可在下游继承的公开抽象类,以及 `DenseTensor` 对 `Allocation` 的要求 |
| 影响 | 只影响大数组预处理的吞吐。**不阻塞** —— 第一版走拷贝互转即可 |

### Q-14 · `insight::Array` 的拷贝构造是共享还是深拷贝

| | |
|---|---|
| 现象 | `include/insight/core/array.h:72` `Array(const Array &other)` 存在,但语义未核实。若是共享缓冲 + 原子计数,则可照搬 Tensor 的 `__lanesclone` 方案(D24) |
| 需要 | 读 `src/core/array.cpp` 的拷贝构造实现 |
| 影响 | P13 的 Insight7 预处理路径。保底方案与 Tensor 一致(整数句柄表过 Linda),**不阻塞** |

### Q-15 · vendored Penlight 与用户系统 Penlight 并存

| | |
|---|---|
| 现象 | 我们 vendor `pl.*` 到 `lua/paddle/_vendor/pl/`;用户环境里可能另有一份系统 Penlight。两份 `List` 类的实例互不 `is_a` |
| 倾向 | 文档说明"跨库传集合时传裸表,不传 `List` 实例",并暴露 `paddle.pl` 让用户能拿到我们这一份 |
| 影响 | 用户体验,**不阻塞** |

### Q-16 · Lua 5.2 的 `ipairs` 是否尊重 `__index`

| | |
|---|---|
| 现象 | 实例 raw 表保持空(D-R17)导致 `ipairs(layer)` 的行为**跨版本不一致**:5.1/LuaJIT 的 `ipairsaux` 用 `lua_rawgeti`(`lbaselib.c`),一次都不迭代;5.3/5.4 用 `lua_geti`,能正常走 `__index`。**5.2 属于哪一边未核实** |
| 为什么要问 | `nn.LayerList` 改为继承 `Layer`(R22)后,`ipairs(ml)` 是最自然的写法。我们已决定**不救它**、改用 `ml:iter()`,但测试要断言五个版本的实际行为,得先知道 5.2 的答案 |
| 需要 | 读 Lua 5.2 的 `lbaselib.c`,或直接在 5.2 上跑一次(M0 可顺手做,不需要 libpaddle) |
| 影响 | 只影响测试断言与文档措辞。**不阻塞** —— 结论无论哪一边,处置都是"文档只用 `ml:iter()`" |

### Q-17 · LuaJIT 上 `debug.setupvalue` 能否给 `load` 出来的函数注入 upvalue

| | |
|---|---|
| 现象 | `_args` 沿用 argcheck 的机制:「生成源码 -> `loadstring` -> 逐个 `debug.setupvalue` 注入 upvalue」。**这条路在 LuaJIT 上没验过。** |
| 为什么要问 | 它是 D-R26 的**命脉**。挂了不是"慢一点",是**冷路径 API 全线退回 `_wrap`** |
| ~~需要~~ | ~~M0 #22。纯 Lua,不需要 libpaddle,现在就能做~~ |
| 影响 | **必须在 P5 之前有答案。** 挂了不是翻案,是 `_args` 走解释式降级路径(§4.7 已设计这条兜底),但性能与代码形态都要重估 |
| ✅ **已关闭(2026-10-21)** | **M0 #22 实测通过**:Lua 5.1.5 与 LuaJIT 2.1(`2.1.1774896198`)上 `debug.setupvalue` 均能给 `loadstring` 出来的函数注入标量与表 upvalue,结果正确。`_args` 的主路径在 P5 之前无需降级 |

### Q-18 · `_args` 的规则表是否也用来生成 API 文档

| | |
|---|---|
| 现象 | 规则表里已经有 `help=`,argcheck 用它渲染 usage。同一份数据本可以直接产出 API 文档 |
| 倾向 | 做。**签名和文档从同一处来,是唯一能保证两者不漂移的办法** —— 否则 `plan/api/*.md` 会慢慢和代码对不上 |
| 为什么现在不定 | 要等 `_args` 的 schema 定型,而那要到 P5 |
| 影响 | 不阻塞。但**越晚做越亏**,因为手写文档会先积累起来 |

### Q-19 · `out = ` 参数要不要做

| | |
|---|---|
| 现象 | `zeros` / `ones` 等的规范签名里有 `out=`(`python/paddle/tensor/creation.py:1807`),写进调用者预分配的 Tensor。它**不只是 torch 风格的改名,是一个能力**:显存复用 |
| 与 C12 的关系 | C12 挡的是**命名**;`out` 是**语义**,所以不能靠 §2.1.4 那张表直接否掉 |
| Paddle 原生等价物 | `paddle.assign(x, output)` —— 能力已有,只是不在每个算子的签名上 |
| 倾向 | **v1 不做。** 2000+ 个生成算子每个都多一个可选参数,而收益(省一次分配)只在显存紧张的推理场景显现;真有需求时用 `paddle.assign` 或单独论证 |
| 影响 | 不阻塞。但要在 `plan/api/` 的模块文档里**明说不做**,否则会被当成遗漏反复提出 |

### Q-20 · `decorator_utils.py` 里是否有"壳改了语义"的例外

| | |
|---|---|
| 现象 | D35 决定整层跳过,依据是 35 处 `wrapper.__signature__ = inspect.signature(func)` —— 壳只动参数、内层签名不变。但个别装饰器名字看起来不像纯改参(`legacy_reduction_decorator` / `view_decorator` / `maxpool_decorator`) |
| 需要什么才能关 | 逐个读那几个 wrapper 的函数体,确认它只做参数搬运(`kwargs[a] = kwargs.pop(b)` 一类),不做 dispatch / 不改返回值 |
| 倾向 | 跳过。但**发现任何一个改了行为的,单独记一条,不默认放行**(`AGENTS.md` §4) |
| 影响 | 不阻塞 G0;必须在 P3(算子代码生成)之前查完 |

### Q-22 · phi 层有没有**不依赖 pybind** 的 DLPack 通道

| | |
|---|---|
| 现象 | 「语言无关 = C ABI + 一份内存描述协议」(`research/ecosystem.md` §2)。DLPack 正是深度学习圈已经标准化的那份描述(torch/tf/jax/cupy 互传张量用它),**且它本身就是 C ABI,与 Python 无关**。Paddle 有 `python/paddle/utils/dlpack.py:81 to_dlpack` / `:144 from_dlpack`,但 C++ 侧的转换逻辑我只在 `paddle/fluid/pybind/tensor.cc` 一带搜到,`paddle/phi/api/lib/` 下没搜到 —— 也就是**包在 pybind 里,capsule 本身是 Python 对象** |
| 需要什么才能关 | 读 `paddle/fluid/pybind/tensor.cc` 里 DLPack 的实现,确认它到底调了 phi 的哪些公开 API;再确认 phi 有没有对外暴露等价能力。结论只有两种:**(a) 有** -> Insight7 ↔ `paddle.Tensor` 的边界直接定为 DLPack;**(b) 只在 pybind 层** -> 我们照着它对 phi 公开 API 重写一遍(不改上游,C10) |
| 为什么重要 | 它决定 **Insight7 内存协议怎么定**,而那个协议在 Tensor↔Array 零拷贝、DataLoader、Lanes 跨线程、将来 InsightPlot 上全是关键路径。**顺带解决一个挂着的旧问题**:`DType`/`Place` 现在还要在 Insight7 与 Paddle 的边界上转换一次(R28 备注),两边都认 DLPack 的话这个转换就不存在了 |
| 影响 | **不阻塞 G0,但应在 Insight7 协议动刀之前查完** —— 现在改最便宜,晚半年是三个仓库一起动 |

**进度备注 1(2026-10-23,Insight7 侧已落地)**:Insight7 的原生 DLPack v1.3 桥接已完成 —— C ABI 层(`include/insight/c_api/dlpack.h` + `src/core/dlpack.cpp`,5 个导出函数,8/8 gtest)+ Lua 绑定(`ins.to_dlpack(arr)` / `ins.from_dlpack(managed)` / `ins.from_dlpack(shape, dtype, bytes[, strides])` 便捷入口,`DLManagedTensor` userdata 带 RAII deleter),lua-pickle 的 `to_native` 已通过 `ins.from_dlpack` 把 numpy ndarray 原始字节映射为 `ins.Array`。

**进度备注 2(2026-10-23,phi 侧已核实 → 判定 (a) 有)**:读源码确认 Paddle 的 DLPack 转换逻辑**不在 pybind 里,在 framework 层纯 C++**:
- `paddle/fluid/framework/dlpack_tensor.h` 是纯 C++ 头(无 pybind),声明 `ToDLPack`/`FromDLPack`/`ToDLPackVersioned`/`FromDLPackVersioned`/`ToDLPackNonOwningImpl`,直接吃 `phi::DenseTensor`
- 实现:`paddle/fluid/framework/dlpack_tensor.cc:338-411`(`ToDLPack`:338,`FromDLPack`:406);编译归属 `cc_library(dlpack_tensor, SRCS dlpack_tensor.cc, DEPS dlpack phi)`(`paddle/fluid/framework/CMakeLists.txt:537-540`)
- pybind 的 `paddle/fluid/pybind/tensor.cc:639 TensorToDLPack` 只是 PyCapsule 包装壳,底下调 `framework::DLPackTraits<T>::ToDLPack`
- phi 层本身(`paddle/phi/**/*.cc`)没有 DLPack 符号;`paddle/phi/api/include/compat/c10/util/UniqueVoidPtr.h:111` 只是注释提到 DLManagedTensor

**结论:Q-22 = 情形 (a)。** Insight7 ↔ `paddle.Tensor` 边界直接定 DLPack,无需照着重写。**遗留核查项(不阻塞)**:`dlpack_tensor.h` 中仅 `ToDLPack` 带 `TEST_API` 修饰、其余三个没有,且 `TEST_API` 在 Windows 非 PADDLE_WITH_TESTING 下为空宏(`paddle/utils/test_macros.h:17-22`)——若最终以 `libpaddle` 动态库形式链接,需确认这 4 个符号的导出可见性(必要时在补丁层补 `__declspec(dllexport)`);若走静态链接则无此问题。

### Q-23 · Array API Standard 是不是真如我记忆所述

| | |
|---|---|
| 现象 | 我在讨论里说:`data-apis.org/array-api` 正在做"把 numpy 语义**语言无关地**标准化",已剔掉 `np.matrix` / masked array,用严格类型提升取代 value-based casting,numpy/cupy/torch/jax 都在往上靠,且带官方测试套件 `array-api-tests`。**这一整段是凭记忆写的,离线核实不了 —— 按 `AGENTS.md` §4,核实前不算成立** |
| 需要什么才能关 | 走代理(`http://127.0.0.1:7890`)读一遍规范本体,回答三问:① 它是否真的语言中立(还是仍以 Python 类型系统为前提)?② 类型提升规则是否已严格化?③ `array-api-tests` 能不能被非 Python 实现复用,还是绑死 pytest |
| 若属实的价值 | 等于免费拿到**一份包袱已剔的语义规格 + 一批别人已经吵完的设计决策 + 一套可直接跑的验收测试** —— 那 Insight7 的语义基线就照它定,能省掉大量自己拍的决定(而自己拍的每一条,将来都要自己维护) |
| 影响 | 不阻塞 paddle-lua 任何节点;影响的是 Insight7「慢慢对齐 numpy」那条线的起点选择 |

### Q-24 · `WITH_PYTHON=OFF` 下 `jit::Layer` 的 forward 撞 fc 算子 + oneDNN 上游 bug

| | |
|---|---|
| 现象 | `tools/smoke/smoke_jit_load.cc` 实测:`jit::Load` 加载 `multi_program_load/export` 成功(Predictor 与 New 两引擎路径都能读入 .pdmodel/.pdiparams/.meta、构造 Layer、创建引擎),但 **forward 执行 fc 算子时失败**:Predictor 引擎路径抛 `NotFoundError: OneDnnContext does not have the input W`(`paddle/phi/backends/onednn/onednn_context.cc:347`,operator `< fc >`);New 引擎(InterpreterEngine)路径在 oneDNN context 初始化后 0xC0000005。已确认 sample 网络里确实含 fc 算子(pdmodel 二进制扫到 `fc` 字符串 4 次) |
| 已排查 | ① `FLAGS_jit_engine_type="New"` 绕开 Predictor 分析管线后仍崩(0xC0000005) → 不是 Predictor 独有;② `FLAGS_use_mkldnn=false` 后 oneDNN v3.6.2 仍被初始化(`onednn_context.cc:81`) → fc 的 oneDNN kernel 在无输入名映射时无条件撞墙;③ fc oneDNN kernel 查输入名 `W`,而 `SetInputsName` 只在 `operator.cc:3194`(老执行器)与 `onednn_instruction.cc:523`(新执行器)有条件调用 |
| ~~需要什么才能关~~ | ~~不需要现在关。判定:上游既有 bug,非无 Python 构建特有~~ —— `multi_program_load` 是 2022 年的导出 sample,fc + oneDNN kernel 的组合在新版 Paddle 上从未被这条路径验证过(上游 `test/cpp/jit/CMakeLists.txt:2` 只 `NOT WIN32` 且 CI 带 Python)。Lua 侧 P8 `jit::Layer` 落地时:优先用不含 fc 的模型 / 新导出产物验证;或届时打补丁 |
| 影响 | **不阻塞 G1**。T-M0-17 的落点是「`jit::Layer Load()` 符号与加载链在无 Python 下可用」——已验证;forward 的 fc+oneDNN 问题记入 P8 jit 模块的坑清单 |
| ✅ **翻案(2026-10-25)** | **「fc+oneDNN 是 New 引擎 0xC0000005 根因」不成立。** 用无 fc 的 tiny 网络(add+add+relu,Python 3.5.0.dev OldIrGuard 导出)复现同一 0xC0000005,`dumpbin`/GLOG 定位真根因 = **`interpreter_engine.cc` 的 `@fetch` 后缀断裂**:`FunctionSchema::OutputArgNames()`(function_schema.cc:39-42)统一给输出名加 `@fetch`,而 New executor 建的 scope 变量是裸名(`relu_0.tmp_0`)→ `FetchOuts` 查空指针 + `skip_gc_vars` 不匹配致 GC 回收输出。上游 Python 默认走 Predictor 引擎、从不经过 InterpreterEngine,所以这条断裂从未被上游撞见。**已修复**:`patches/paddle/0002-jit-interpreter-engine-fetch-suffix.patch`(置 `StripFetchSuffix`,两处调用点)固化,`git apply -R` 可逆验证通过;`smoke_jit_tiny.cc` C++ 直连 PASS(`out[0]=2.5`)。fc 的 Predictor `NotFoundError` 仍是独立上游缺陷,后续验 fc 网络时再处理 |

### Q-25 · 宿主 Lua 进程在 `jit::Layer` forward 后退出竞态 0xC0000005

| | |
|---|---|
| 现象 | 修复 Q-24 的 `@fetch` 断裂后,所有功能正确(`jit_load`/`function_names`/forward 数值 2.5),但 **luajit 宿主进程在脚本正常结束后于 lua_close 阶段确定性 0xC0000005**(两次复现,退出码 -1073741819) |
| 证据 | ① C++ 直连 `smoke_jit_tiny.exe` 同流程**干净退出(exit 0)** → 不是引擎/绑定逻辑错;② `os.exit(0)` 干净 → 崩溃在 `lua_close`(跳过它就不崩);③ 只 Load 不 forward 干净 → 与 load 无关;④ 显式 `collectgarbage` 释放 layer/输出后仍崩 → 与 LuaLayer 析构无关;⑤ **forward 后忙等 2 秒再退出干净** → 时间敏感;⑥ GLOG:forward 期间 New executor 起 `HostTasks` 线程池,serial_run 后变 `GarbageCollector_thread_0`/`DeviceKernelLaunch_thread_0`(`nonblocking_threadpool.h:251`),且 `onednn_context.cc:81` 出现在两个不同线程 ID → **AsyncWorkQueue 线程池与宿主 lua_close/进程退出的时序竞态**(线程未 join 完就 exit) |
| 需要什么才能关 | 上游层面:`ProgramInterpreter` 析构时 join 异步线程池(或 phi 全局线程池显式 shutdown);或宿主侧规避(进程退出前给线程池 wind-down 时间)。**不阻塞 M1**:2.8 验收 smoke 以 `os.exit(0)` 收尾(探针实证干净),文档已注明;真实「Python 训练 / Lua 推理」场景脚本退出时也会撞,需在 P8 落地时一并处理(jit 模块文档已挂 Q-25) |
| 影响 | P8 `jit::Layer`;**不阻塞 2.8 完成** |

### Q-27 · 录制程序带 builtin.shadow_output 时 no-Python interpreter 崩溃(0xC0000005)

| | |
|---|---|
| 现象 | trace 录制的静态图数据流 `pd_op.data ×5 → pd_op.batch_norm_ → builtin.shadow_output`,`run_program_ad_func` 执行时崩溃(exit -1073741819 = 0xC0000005,偶发栈异常 0xC0000409)。**删掉 shadow_output(不调 trace:output)时同一程序执行成功且数值正确** —— 崩点锚定在专项 pass 或 interpreter 的 shadow_output 指令 |
| 已排查 | ① 非 batch_norm 6 输出 op 本身:is_test=0/1 在无 shadow_output 时都成功;Python 保存的 eval 图结构与我们完全一致(`1.batch_norm_` is_test=true + 5 输入,`py_bn.json`);② 不随 op class 变化(BatchNormOp 与 BatchNorm_Op 同样崩);③ TRACE_CLS_OVERRIDE(batch_norm→batch_norm_)已让录制 op 与 Python eval 图一致,崩溃依旧;④ `RemoveShadowFeedPass` 只处理 `pd_op.shadow_feed`(PhiKernelOp),不碰 builtin shadow_output —— 崩点另有其处;⑤ 剩余候选:`ApplyIrPass`(含 `PdOpLowerToKernelPass` 与 `InplacePass`,`run_program_impl.cc:566-575`)与 interpreter 执行 builtin op 的路径 |
| 需要 | 二分 pass 链:临时把 shadow_output 换成不触发它、或单跑 InplacePass 看崩不崩;核对 `builtin.shadow_output` 手写 attr 与 `AppendShadowOutput`(`pir.cc:2247-2265`)逐字段一致 |
| 影响 | P15-A ResNet18 trace 验收(15-to-static.md §5 前两条)。不通过则 ResNet18 前向 trace 无法完成 |

### Q-21 · 上游有没有「显式 `None` 与缺省含义不同」的参数

| | |
|---|---|
| 现象 | 我们的 `nil` 一律等于「没给」(D30 的 3^N 后果,`foundations.md` §4.5),所以 Python 里「传 `None`」与「不传」若含义不同,Lua 侧就**表达不出来** |
| 需要什么才能关 | 在生成器读到的规范签名上普查:默认值不是 `None`、但函数体内又对 `None` 做特判的参数。有几个?各是什么语义? |
| 倾向 | 大概率极少甚至没有(Paddle 的惯例是默认值就写 `None`,`sum` 的 `axis` 在 yaml 里默认是空 `IntArray`,`ops.yaml:5455`)。**但没查之前不许当成没有** |
| 影响 | 不阻塞 G0;P3 前查完。若真有,api 文档要逐个点名并给显式写法(如 `paddle.NONE` 哨兵),不能靠传 nil |

### Q-28 · pd_op_full 创建的 tensor 默认 `stop_gradient=true`,与 Python `paddle.ones` 默认 False 不一致

| | |
|---|---|
| 现象 | `paddle.autograd.grad{outputs=y, inputs={x}}` 在 `y = multiply(x, w)`、x/w 未显式 `set_stop_gradient(false)` 时报 `FatalError: Null autograd_meta gotten from unsafe_autograd_meta()`(utils.cc:119)。Python `paddle.ones((2,2))` 出来的 tensor **默认可反传**(stop_gradient=False,建图);Lua 侧 pd_op_full/pd_op_ones 的 C 直调产物默认不跟踪 |
| 已排查 | 2026-11-26 探针实测:`x:set_stop_gradient(false)` 后 grad 正常返回(dx=3.0/dw=1.0,数值正确);不设即 Null autograd_meta。差异在 tensor 创建层,不在 autograd.grad |
| 需要 | 决策:C 层建 tensor 时是否镜像 Python 默认(stop_gradient=False)?涉及 tensor 创建的 C ABI 全链(pd_op_* 输出),改默认影响面大,需产品层(P1/P6 契约)定;定之前文档示例一律显式 `set_stop_gradient(false)` |
| 影响 | 用户从 Python 迁移的第一体验(照抄代码不反传,报错信息不指向原因)。不阻塞文档站(示例已显式设置) |

### ✅ Q-29 · `require "insight"` 抛 bare "C++ exception"(2026-11-28 关闭:诊断命令的 PATH 没生效,非产品 bug)

| | |
|---|---|
| **结论** | **不是环境/代码问题,是我自己诊断命令的 bug。** 凡用内联 `cmd /d /s /c "set CUDA=...&& set PATH=%CUDA%;%PATH%&& ..."` 启动的进程,**PATH 从未被修改**——cmd 对整行做**解析期**变量展开,`%CUDA%` 在 `set CUDA=...` 执行前就展开为空(实测 `cmd /c "set FOO=hello&& echo [%FOO%]"` 不输出 hello)。于是 Insight7/vcpkg 目录不在 PATH → `insight/init.lua` 的 `_find_and_load_backends()` 预载后端 DLL 找不到其依赖(openblas 等)→ `require "_insight"` 抛裸 C++ exception → lua-pickle 降级为嵌套 table。**走 .bat(逐行执行,变量展开在 set 之后)的进程一律正常**——16:42/16:58 两次 GPU cifar 成功、此前全部 bat 驱动回归全绿,与之完全吻合。故 Q-29 无产品侧待修项 |
| 排查中暴露的**真问题**(已修/已记) | ①`Cifar10: dataset` 的 degraded 分支按 "raw bytes" 写、实际拿到嵌套 table,把"insight 未加载"误报成 `rows 3 != labels 10000` —— **已修**:data 非 string 时明确报"需要 Insight7 且其 DLL 依赖在 PATH"(lua/paddle/vision/datasets/cifar10.lua);②Insight7 侧(`_find_and_load_backends` 依赖 PATH 定位后端依赖)属跨仓健壮性,只记不擅自改;③**自身纪律**:环境敏感命令一律写 .bat 或 `cmd /v:on` + `!VAR!` 延迟展开,永远不要 `set X=..&& set PATH=%X%;..` 内联 |
| 关前会诊 | 2026-11-28 下午 1 小时:归档/pickle/insight 三链路逐层排除;位置相关(16:42 原路径成功 vs 16:53 拷贝失败)最后被反例推翻——**内联跑原路径同样失败**,唯一变量是启动方式(bat vs 内联) |

### ✅ Q-30 · `pd_tensor_to_host_buffer` 忽略 strides——非连续视图的 item()/print 静默错值（2026-12-05 已修，用户拍板）

| | |
|---|---|
| **结论** | **已修**（`csrc/capi/tensor.cc` `pd_tensor_to_host_buffer`）：非连续张量（`!src.is_contiguous()`，`tensor.h:675`）在 memcpy 前先 `paddle::experimental::assign(src)` 物化——与紧邻的"非 CPU 张量走 copy_to"同款；assign 正是 Python `Tensor.clone` 用的 `assign_ad_func`，strided 物化已被验证。修后实测：`a.T`={{1,4},{2,5},{3,6}}、`a["::-1"]`={{4,5,6},{1,2,3}}（原越界读 0）、列切片/反向列全对。`x.T` 随之恢复为**不物化的直通视图**（Python 别名语义） |
| 波及面(修前实测) | ✗ `x.T`/transpose、✗ 列切片、✗ 反向切片（打出 OOB 0）、✗ 反向列切片；✓ 行切片/concat/stack/reshape/gather（连续）。反向切片是 D14 文档化面 ⇒ 已发布功能静默错值，故必须修 |
| **★ 重建踩坑（必读，复发概率高）** | 重编时 `FindLibPaddle.cmake` 的 `file(GLOB "${PADDLE_ROOT}/build-*")` **按字母序**——`build-cuda` < `build-nopy`，build-cuda 存在后**静默切到 GPU 库**（CPU `paddle_core` 导入 811 个 GPU 符号 + NCCL flags，运行时 WinError 127 入口点缺失）。**正确重编配方**：`vcvars64` → `set PADDLE_LUA_LIBPADDLE=E:\code\Paddle\build-nopy\libonednn.lib`（env 钉法优先于 glob；**DIRECTORY 必须是构建根**，phi.lib/单库不行）→ `set PADDLE_ROOT=E:\code\Paddle` → `cmake -S . -B build-test`（**必须显式 configure**，`cmake --build` 不因 env 变化重跑）→ `cmake --build build-test --target paddle_core -j6`。脚本在 `build-test\dl-deps\rebuild_core_cpu.bat`（本地启动器，不入库） |
| 遗留 | GPU 版 `build-test-cuda\paddle_core.dll` 仍是旧代码，需用同款流程（CUDA 构建环境）重编才吃到此修复；CUDA 套件按用户裁定搁置 |


### Q-31 · GPU 版 CUDA 全量 busted 同进程崩 —— ✅ 已关闭(2026-12-06,**非产品 bug,是 harness 混用**)

| | |
|---|---|
| 现象 | `busted64_cuda.bat` 无参跑(读到 `.busted` CPU 配置)4 连崩 0xC0000005、零输出;单跑 `cuda_spec`(5/5)与 `custom_gpu_spec`(1/1)各自全绿 |
| 已排查 | A/B:临时回退到裸表 shape() 版全量同崩同签名 ⇒ 与 Size/argrule 化改动无关(2026-12-04) |
| **根因(cdb 现场,2026-12-06)** | 崩在**加载阶段**不是退出:`ModLoad` 里先加载 `build-test\paddle_core.dll`(**CPU 版**),再加载 `build-test-cuda\phi.dll`(**GPU 版**)——`.busted` 的每个 CPU spec 开头都有 `package.cpath = "./build-test/?.dll;" .. cpath`(spec cpath 显式前置 CPU 目录),而 CUDA 启动器的 PATH 里是 GPU 的 `phi.dll/common.dll`。两版本链进一个进程 → `paddle::framework::InitDevices` → `phi!memory_utils::Copy` 里 `call r10`(`r10=abababab...` 未初始化堆模式)AV |
| **证据** | ① 产品场景不崩:GPU 脚本(`ones/sum`)与训练循环(50 轮 matmul 前反向)、`luajit -i` 交互 REPL 自然退出全部 **RC=0**;② 正确跑法 `busted64_cuda.bat spec-cuda`(两 spec 同进程)**6/6, BUSTED=0**;③ cdb 栈与 ModLoad 顺序见本条 |
| 修法(harness) | `busted64_cuda.bat`:无参默认跑 `spec-cuda`(不读 `.busted`);参数含 `spec` 但不含 `spec-cuda` 时**拒绝执行**并给出两条正确入口(CPU 用 busted64.bat)。脚本为本地启动器(不入库) |
| 附带教训 | **app 目录优先于 PATH**:vcpkg `tools\luajit\` 里放过 CPU paddle DLL 副本时,即使 CPU 启动器把 build-nopy 放 PATH 首位也会被盖掉(实测 CPU 全量崩);换 GPU 副本又反过来毒害 CPU。该目录内**不放任何 paddle DLL**,由每个启动器/用户 PATH 决定版本 |


## 2. 已关闭

| # | 问题 | 结论 | 关闭时间 |
|---|---|---|---|
| C-01 | sol2 能否支持 Lua 5.5 | ❌ 不能。无 `compat-5.5.h`,3 个 issue 全 open。**5.5 出局** | 2026-08 |
| C-02 | Lanes 能否做成可选依赖 | 不需要回答 —— **已决策强制依赖** | 2026-08 |
| C-03 | Torch7 堆追踪是否默认开启 | ✅ 默认开(`init.lua:189`)。我们也应默认开 | 2026-08 |
| C-04 | `.pdparams` 是不是 pickle | ✅ 是,protocol 4,内容只有 `dict[str, np.ndarray]`,无 Paddle 类 | 2026-08 |
| C-05 | 是否需要改 Paddle 上游 | ❌ 不需要。`tensor.h` 公开 API 足够 | 2026-08 |
| C-06 | Lua 有没有可用的 AST 库 | ✅ 有。luacheck `parser.lua`,5.1-5.4+LJ,MIT,自身跑在 5.1 | 2026-08 |

### ✅ Q-11 · `LuaTensor` 用 sol2 usertype 还是 Lanes deep userdata(2026-08-03 关闭)

| | |
|---|---|
| 原冲突 | `02-binding.md` 写普通 sol2 usertype,`13-lanes.md` 要求 deep userdata,两者不兼容 |
| 结论 | **与 sol2 对齐,不用 deep userdata。** 跨 lane 靠 `__lanesclone` + `paddle::Tensor` 自带的 `shared_ptr` 原子计数 |
| 为什么 | deep userdata 的价值是"给共享 C 对象做原子引用计数",而这件事 `shared_ptr` 已经做了。套两层是重复劳动,还把 P2 绑死在 Lanes 上 |
| 遗留 | `__lanesclone` 的签名待核实(转为 Q-02);不可用时走句柄表退路 |
| 决策记录 | D-R17 |

### Q-12 · Insight7 Lua 绑定的 `axis` 是 0-based —— ✅ 2026-08-03 已决(待实施)

| | |
|---|---|
| 现象 | `bindings/lua/insight/reduction.lua:18` `native.sum(x, axis, keepdims or false)`、`indexing.lua:40` `native.argsort(x, axis or -1)` —— **直接透传,无 1-based 转换**。而 `bindings/julia/Insight.jl:726-729` **做了转换** |
| 关键发现 | 同一个 Lua 绑定里,**成员索引/切片已经是 1-based** —— `bindings/lua/insight_lua.cpp:212-266` 的 `lua_spec_to_cpp` 做了转换。所以 Insight7 的 Lua 绑定**内部就不自洽**:`a["1:3"]` 1-based,`ins.sum(a,1)` 0-based |
| 结论 | **人已拍板(P1):改。** 原话"Insight7 的 bug 以后是要修的,以后会顺手修复的,成员索引和维度索引都要 1-base"。按 **bug** 修(不是 breaking change),依据是 Julia 绑定已转换 + Lua 侧切片已转换,axis 属于漏做 |
| 待办 | 在 Insight7 仓库改 `bindings/lua/insight/*.lua`,统一走 `to_c_axis(axis, ndim)`;负数轴保持原样;`axis = 0` 报错。**顺手做,但要在 P12 之前完成。** 落地细节见 `plan/foundations.md` §3.4 |
| 为什么留在这里 | 它从"未解问题"变成"已决待实施",**不是已完成**。修完之前 P12 的 transforms 不能依赖 axis 语义 |
