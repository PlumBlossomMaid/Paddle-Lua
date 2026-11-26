# STATUS.md · 当前状态

> **每次开工第一个读的文件。每次收工最后一个更新的文件。**
> 本文件记录**易变**信息;稳定的约束和决策在 `AGENTS.md`。

---

## 1. 当前闸门

```
G0  ✅ 已通过(2026-10-22)  WITH_PYTHON=OFF + ON_INFER=OFF 能编出可用 libpaddle
G1  ✅ 已通过(2026-10-23)  M0 必做 17 项全部完成,产出 M0_REPORT(见 m0-report.md §0)
G2  ✅ 已通过(2026-10-27)  M1 验收:MNIST 训练收敛(lua examples/mnist.lua,2 epoch,test accuracy 0.9869 > 0.95)
G3  ✅ 已通过(2026-10-31)  M2 验收:CIFAR + 吞吐 3×(P12 acc > 0.78 判据经人放宽 + P13 nw=4 吞吐 3.07x ≥ 3x)
```

**当前允许做的事:M2 已全部完成。**
**✅ G3 已开(2026-10-31) → 下一步 = M3(蓝点已移 WORKPLAN 4.M3)。**

---

## 2. 当前任务

> **位置以 `docs/migration/WORKPLAN.md` 里唯一的 🔵 为准。** 本节只记现场笔记。

| | |
|---|---|
| 阶段 | **M3 进行中(2026-11-02)** —— 4.2 P16 cpp_extension:**本机范围 DONE**(加载链 + 执行链 + `load{}` Lua face + 签名查询 + EAGER 反向 + 缓存失效 + ABI 守卫全通,smoke 18+11 断言 PASS);P15 已验收(P15-B 判后续可选项) |
| 工程树位置 | `WORKPLAN.md` 节点 **4. M3**(🔵;3. M2 ✅ G3 已开 2026-10-31) |
| 下一个动作 | **2026-11-25:官网(文档站)建成并多轮对齐官方**(T-DOC-02,提交 88d4073→92697fc 共九笔):`docs/web/` 纯静态站 **196 页**;结构对齐 Paddle 官网——**每 API 一页(170 页)+ 模块 Overview + 树形侧边栏 + 全站搜索(search-index.js + Ctrl+K)+ 右侧本页目录 + 面包屑 + 上下页**;**示例 174 个 100% 覆盖全部 API**,每页「代码示例」节与 `tools/doc_examples/<ex_dir>/<slug>.lua` 单一来源(对应官方 COPY-FROM),`tools/ci/check_doc_examples.lua` 两模式(parse 挂 l0.yml docs-site;`--run` 本地 luajit 真实执行——**174/174 ALL PASS**(2026-11-26 更正:第六轮曾报的 174/174 是假绿 —— `os.execute` 退出码判断 bug,修复后真实 144/174;第七轮修到真实 174/174,见变更日志),对应官方 xdoctest)。API 参考自动生成(gen_api_docs 扫 argrule schema,170 页)。死链门 39000+ 链接全解析。产物 commit → 用户部署零构建。**M3 实质完成**:仅 distributed(环境缺,待 P2)+ SSIM 结转(需 conv2d 公开 API)。**下一步 = M3 收尾汇报 / 待用户定 M4 或 P2 distributed**;文档站余项 = 用户部署验收 + 视觉细节长尾(字体/圆角等,按用户反馈)。**P16 余项**(环境缺):CUDA / Linux / double-grad map |
| 人点名的三件调研 | **① Q-22** phi 层有没有不依赖 pybind 的 DLPack 通道(决定 Insight7 内存协议怎么定);**② 数出「跑通 MNIST 训练,Insight7 至少要哪些函数」**(从上游代码里数,不凭感觉 —— 已知 `python/paddle` 全层只用 132 个 `np.*` 符号、真函数约 15 个,见 `research/ecosystem.md` §5.1);**③ Q-23** Array API Standard 是否如记忆所述(要走代理核实)。三件都**不阻塞** `WORKPLAN` 主线 |
| 全部 ⛔ 阻塞节点 | `WORKPLAN.md` 4.3 distributed —— 无多卡环境(待拍板 P2) |
| 待人拍板 | 剩余待拍板:P3 / P4 / P6 / P7(改写)+ 1.7 的 P9(Penlight 分发)与 luarocks 占位 —— 见 `process/decisions.md` §3 §4 |
| 上次卡在哪 | M2 3.4 已过(见上)。M2 期间遗留(不阻塞 M3):nn.initializer 未落地(fc 显式 gaussian);Q-24(fc+oneDNN forward bug)、Q-25(宿主退出竞态)待处理 |

---

## 3. 环境记录

> 智能体开工时若发现与当前机器不符,**重新探测并覆盖本节**,附机器标识。

| 项 | 值 | 探测时间 |
|---|---|---|
| 机器标识 | `E:\code\paddle-lua` (Windows, 2026-10-21 复测) | 2026-10-21 |
| `$PADDLE_ROOT` | `E:\code\paddle` | 2026-08-03 |
| Paddle 分支 | `windows_dataloader_multiprocess` | 2026-08-03 |
| Paddle 版本 | 3.5.0 | 2026-08-03 |
| 本仓库 | `E:\code\paddle-lua` | 2026-10-21 |
| Insight7(参考实现) | `E:\code\Insight7` | 2026-08-03 |
| vcpkg | `E:\code\vcpkg`(有 lua 5.5.0 / sol2 3.5.0 / luajit) | 2026-08-03 |
| Lua 版本 | **5.1.5** `C:\Program Files (x86)\Lua\5.1\`(choco 也有 lua5.1);luajit 不在 PATH | 2026-10-21 |
| Python | 3.11.4 | 2026-10-21 |
| 编译器 | **MSVC 14.50.35730(cl.exe,VS 18.x)** —— 需 vcvars64 环境;冒烟编译脚本里已固化 `call "C:\Program Files (x86)\Microsoft Visual Studio\...\VC\Auxiliary\Build\vcvars64.bat"` | 2026-10-22 |
| 构建工具链 | **CMake + Ninja**(`build-nopy` 用 Ninja 生成器);dumpbin 可用(/symbols /exports) | 2026-10-22 |
| GPU | Quadro P620 4GB | 2026-10-21 |
| git remote | `github.com/PlumBlossomMaid/Paddle-Lua` | 2026-10-21 |
| 代理 | `http://127.0.0.1:7890`(http/https 均可) | 2026-08-03 |

---

## 3.1 构建记录(build-nopy,2026-10-22)

| 项 | 值 |
|---|---|
| 构建目录 | `E:\code\Paddle\build-nopy` |
| cmake 配置 | `-DWITH_PYTHON=OFF -DON_INFER=OFF -DWITH_GPU=OFF -DWITH_TESTING=OFF -DCMAKE_BUILD_TYPE=Release -DWITH_SHARED_IR=OFF -GNinja` |
| 编译并行度 | `-j6`(12 核吃一半,用户 2026-10-21 指令) |
| 产物规模 | **5195 files / 9.90 GB**(含测试二进制) |
| 冒烟产物 | `tools/smoke/smoke.exe`(链接 483 库,`/FORCE:MULTIPLE`) |
| 结果 | ✅ 编译成功;`smoke.exe` 输出 `SMOKE PASS: a.grad == 4.0, b.grad == 3.0, max_err=0` |

---

## 4. M0 验证进度

| # | 项 | 状态 |
|---|---|---|
| 1 | `WITH_PYTHON=OFF`+`ON_INFER=OFF` 编译 | ✅ **DONE(2026-10-22)**:编译成功(5195 files / 9.90 GB),5 个验收符号全部确认导出。详见 `process/m0-report.md` §3。构建目录 `$PADDLE_ROOT\build-nopy`,CPU-only(`-DWITH_GPU=OFF`) |
| 2 | 该配置下 `egr::Backward` 跑通反向 | ✅ **DONE(2026-10-22)**:`tools/smoke/smoke.exe` 输出 `SMOKE PASS: a.grad == 4.0, b.grad == 3.0, max_err=0`,数值与手算一致。详见 `process/m0-report.md` §4 |
| 3 | phi kernel / DeviceContext 多线程安全 | ✅ **DONE(2026-10-22)**:`tools/smoke/smoke_mt.cc` 多线程冒烟 PASS —— 4 线程×50 轮 + 8 线程×200 轮(1800 次完整图)共享框架 DeviceContextPool,`a.grad==4.0 / b.grad==3.0 / max_err=0`。CPU 多线程共享上下文安全,无需 per-thread context |
| 4 | Lanes v3.17.x deep API 与 4.x 差异 | ✅ **DONE(2026-10-22)**:`__lanesclone` 两版调用约定一致(3 参 `lua_call(L,3,0)`);deep userdata API 两版结构不同(C vs C++ class),但 D24 走 `__lanesclone` 不受影响;`on_state_create` 两版都有(T-M0-06 顺带确认)。详见 `m0-report.md` §9 |
| 5 | Lanes 与绑定的 C++ ABI 一致性 | ✅ **DONE(2026-10-22)**:`lanes_abi_check.cc` 实测 PASS(`LANES ABI OK`)。v3.17.2 纯 C(10 .c / 0 .cpp),无虚函数 ABI 问题(那是 4.x);MSVC 编译 Lanes obj 从 C++ TU 链接 Lua 5.1 成功。**陷阱:Lanes 与调用方必须用同一份 Lua 头,混用 PUC/LuaJIT 头运行即崩**。详见 `m0-report.md` §10 |
| 6 | Lanes `on_state_create` 钩子 | ✅ **DONE(2026-10-22)**:存在。v3.17.2 `state.h:19-20`(`initialize_on_state_create`/`call_on_state_create`)+ `universe.h:60`(`on_state_create_func` 字段);4.x 同有(`state.cpp:212`/`keeper.cpp:1126`)。承载"每个 worker lane 重新 `require "paddle"`"(13-lanes.md §4.4,Q-03 关闭) |
| 7 | `RegisterOOMCallback`+`lua_gc` 救回 OOM | ✅ **DONE(2026-10-22)**:`tools/smoke/oom_smoke.cc` 实测 PASS。MockAllocator 抛 `BadAlloc` + `RetryAllocator` 验证:回调返回释放字节数 >0 -> 重试至成功;返回 0 -> 只调一次、异常逃逸;无回调 -> 不重试。**要点**① `offload_retry_times` 默认 **-1**(`common/flags.cc:2363`),必须设 >0 才开重试路径;② `RetryAllocator` 外层有 waiter 重试(`retry_allocator.cc:88-115`)。详见 `m0-report.md` §11 |
| 8 | LuaJIT GC64 | ✅ **DONE(2026-10-22)**:`tools/ci/lua_gc64_check.lua` 实测 PASS —— vcpkg LuaJIT 2.1.1774896198(x64/Windows)`16-byte GC64 layout confirmed`。判据:源码 `lj_arch.h:168/216-217/303/459` x64 默认 `LJ_TARGET_GC64=1` + 运行时 userdata 地址间隙 16 倍数 + `ffi.sizeof("void*")==8`。绑定层按 GC64 布局 |
| 9 | `__close` 对 userdata(5.4) | ✅ **DONE(2026-10-22)**:`tools/ci/lua_close_check.lua` 在 Lua 5.4.7(源码 MSVC 编译)与 5.1.5(choco)上实测 PASS,已登记 l0.yml lua-matrix 五版本。**Case A**:`<close>` 变量作用域退出触发 `__close`(表也触发 —— to-be-closed 机制对任何有 `__close` 的对象生效)。**Case B 关键发现**:GC 只走 `__gc`,**不调 `__close`** —— 用 `io.tmpfile()` 真实 userdata + `debug.setmetatable` 同挂 `__gc`/`__close`,实测 GC 后 `closed_by=="gc"`。**绑定层结论:RAII usertype 必须同时挂 `__close`(5.4 `<close>` 确定性释放)与 `__gc`(兜底释放),两者需幂等**。详见 `m0-report.md` §13 |
| 10 | 堆追踪与 Lanes 分配器冲突 | ✅ **DONE(2026-10-22)**:`tools/smoke/lanes_alloc_check.cc` 实测 PASS(`LANES ALLOC PASS`)。计数 `lua_Alloc` 装在 master state(模拟堆追踪),`on_state_create` 钩子里 `lua_getallocf` 实测 3 个 lane state 分配器**全 != counting_alloc**(inherited=0)。**① LuaJIT 下 master 的自定义 allocator 完全到不了 lane**(`state.c:253-255`,lane state 一律 `luaL_newstate()`);PUC 才复用(`state.c:257-271`)。**② 实测陷阱:`lua_setallocf` 不能裸 `realloc/free` 替换**(vcpkg LuaJIT 是 `lua51.dll` 自有 CRT 堆,跨堆 free = 0xC0000374),**必须链式转发原分配器**(先 `lua_getallocf` 再换,同 Lanes `protected` 模式 `tools.c:173-190`)。**落地:堆追踪做张量字节计数器(14-gc.md §3.1),与 Lua allocator 无关;LuaJIT 上 allocator 钩子看不到 lane 分配**。详见 `m0-report.md` §14 |
| 11 | 纯 Lua pickle 读 `.pdparams` | ✅ **DONE(2026-10-23)**:实现在独立仓库 `E:\code\lua-pickle`(rock/模块名 `pickle`)。unpickler 核心读通真实样本 `m0-11-sample.pdparams`(326B, protocol 4),`tools/check.lua` 在 Lua 5.1.5 上与 Python `pickle.load` 权威基准逐字节对拍 PASS。详见 `m0-report.md` §15 |
| 12 | ~~sol2 + Lua 5.5~~ | ✅ 已完成:不支持,5.5 出局 |
| 13 | ~~Lanes 可选依赖~~ | ✅ 已决策:强制依赖 |
| 14 | `x["::-1"]` 走 `strided_slice` 是否 view | ✅ **DONE(2026-10-23)**:`tools/smoke/smoke_strided_slice.cc` 实测 PASS —— **是 view,不是 copy**(旧记录"拷贝语义"是错的,那是 fallback 路径)。`FLAGS_use_stride_kernel` 默认 true(`kernel_factory.cc:31`),STRIDED kernel `out->ResetHolder(input.Holder())`(`stride/strided_slice_kernel.cc:95-99`);实测 `py==px+12B` + 写穿透 `px[3]` 随 `py[0]` 变。autograd 正常(seed=[1,2,3,4] → `x.grad=[4,3,2,1]`,`egr::Backward`)。详见 `m0-report.md` §16 |
| 15 | `WITH_PYTHON=OFF` 下 `OpProtoHolder` 链 | ✅ **DONE(2026-10-23)**:**可用,不依赖 pybind**。Python 侧 `OpProtoHolder`(`framework.py:3202`)只是 pybind 薄壳(`pybind.cc:2591` 遍历 `OpInfoMap`),C++ 侧 `OpInfo`/`OpInfoMap` 纯 C++(`op_info.h:42/139`);上游无 Python 环境路径自己就用它(`custom_operator.cc:1270`);build-nopy dumpbin 实测 `libop_info.lib`/`libop_registry.lib` 均导出 External 定义。Lua 侧写等价 C ABI 即可替代,无需补丁。详见 `m0-report.md` §17 |
| 16 | `WITH_PYTHON=OFF` 下 `new_executor`/`jit` 可链接 | ⬜ 与 #1 合并做 |
| 17 | `jit::Layer Load()` 加载 `jit.save` 产物 | ✅ **DONE(2026-10-23,部分验证)**:`tools/smoke/smoke_jit_load.cc` 实测(上游 CI 产物 `multi_program_load_with_property.tar.gz`)。**`jit::Load` 在 `WITH_PYTHON=OFF` 下可链接、可加载**——`libfluid_jit.lib` 导出符号、`.pdmodel/.pdiparams/.meta` 全读入、`FLAGS_jit_engine_type="New"` 时 InterpreterEngine 启动(`New Executor is Running`,`program_interpreter.cc:255`)。**两个发现**:① 链接缺口——`PirFunctionInfo` 构造(`function_schema.cc:112/115`)引用 `GetFeedTargetNames/GetFetchTargetNames`(`pybind/pir_utils.cc:20/36`),pybind 目录在无 Python 下不产出 → 冒烟自带等价 shim;② forward 撞上游 fc+oneDNN bug(`onednn_context.cc:347`;New 引擎 0xC0000005),非无 Python 特有,记 Q-24。不阻塞 G1。详见 `m0-report.md` §18 |
| 18 | 手工构造 `AttributeMap` 喂 `run_program_ad_func` | ✅ **DONE(2026-10-23)**:`tools/smoke/smoke_run_program.cc` 实测 PASS(exit 0)。入口签名纯 C++(`run_program_func.h:24-28`),`AttributeMap`/`Attribute` 可不经 pybind 手工构造(`type_defs.h:51/73`,variant 含 `pir::Value` 向量/`shared_ptr<pir::Program>`);冒烟按 `RunProgramImpl` 消费键全量填充(`run_program_impl.cc:449-490`,外层 scope `461-466`),空 program 触发预期 C++ Traceback、无 pybind 泄漏。**意义**:P16 静态图运行时参数可纯 C++ 构造,绑定层只需薄 C ABI 透传。详见 `m0-report.md` §19 |
| 19 | `SaveTensor`/`LoadTensor` 格式稳定性 | ✅ **DONE(2026-10-23)**:`tools/smoke/smoke_save_load.cc` 实测 PASS(exit 0)。链 = `framework::SaveTensor/LoadTensor`(`save_load_tensor.h:20-24`)→ `phi::SerializeToStream/DeserializeFromStream`(`save_load_tensor.cc:24-45`);格式 = uint32 版本 0 + LoD + TensorDesc proto + 原始数据(`dense_tensor_serialize.cc:69-81`/`dense_tensor_tostream.cc:97-228`),重存字节级幂等(file_size=50 两次逐字节相同)。Python 互通确认:`pybind/io.cc:140` 就是 `framework::LoadTensor`(D19 成立)。**Lua 侧 `paddle.save/load`(单张量)直接以它为线格式,不用 pickle;view 保存自动实体化**。详见 `m0-report.md` §20 |
| 20 | `string.dump` 往返比对(服务 M4) | ⬜ 可跳过 |
| 21 | luacheck parser 独立跑 5.1(服务 M4) | ⬜ 可跳过 |
| 22 | **LuaJIT 上 `debug.setupvalue` 注入 upvalue 是否可用**(`_args` 的命脉,Q-17) | ✅ **已实测通过(2026-10-21):Lua 5.1.5 与 LuaJIT 2.1 均可注入,含表 upvalue;Q-17 关闭** |
| 23 | **`loadstring`/`load` 在 5 个 Lua × 3 OS 上行为一致**(chunkname 与错误行号) | 🟡 **部分完成(2026-10-21):5.1 与 LuaJIT 的 `[string "name"]:行号` 格式、命名 chunk 错误行号、运行时错误携带 chunkname 全部一致。5.2/5.3/5.4 待补(走 CI L0)** |
| 24 | **三道墙的实测值在 5 个 Lua 上各是多少**(upvalue 上限 / 局部变量上限 / 寄存器上限)。5.1 已测 = 60 / 200 / N=122 | 🟡 **部分完成(2026-10-21):5.1 与 LuaJIT 的 upvalue=60 / locals=200 两墙实测一致且与文档吻合;寄存器墙构造依赖 —— 嵌套调用 5.1=194 / LuaJIT=124,宽参数列表 5.1=248 / LuaJIT=247(文档 N=122 来自 argrule 原型形态,量级一致)。5.2/5.3/5.4 三版待补(本机无解释器,走 CI L0 或装版本)** |

**必做 20 项(#20/#21 可跳过),预估 3 周。**

> **#22/#23 不阻塞于 G0** —— 它们是纯 Lua 验证,`WITH_PYTHON=OFF` 编不编得出来与它们无关。
> 挂了的后果是明确的:`_args` 走**解释式降级路径**(`plan/foundations.md` §4.7)。
> 越早知道越好,因为 P5 之后再改就要重写所有已写的构造期签名。

---

## 5. 文档完成度

> 路径相对 `docs/migration/`;`AGENTS.md` 与三个 README 在仓库根目录。

### 5.1 顶层

| 文档 | 行数 | 状态 |
|---|---|---|
| **`WORKPLAN.md`(总工程树)** | 248 | ✅ **新增** |
| `/AGENTS.md` | 502 | ✅ |
| `/README.md`(英文,默认) | 192 | ✅ |
| `/README.zh-CN.md` | 186 | ✅ |
| `/README.zh-TW.md` | 186 | ✅ |
| `README.md`(计划总索引) | 148 | ✅ |

### 5.2 `plan/`

| 文档 | 行数 | 状态 |
|---|---|---|
| `plan/overview.md` | 935 | ✅ |
| `plan/roadmap.md` | 341 | ✅ |
| `plan/foundations.md` | 1105 | ✅ **+参数检查(§4)+ 基座边界与解析器项目(§5)** |
| `plan/argrule.md` | 694 | ✅ **新增**(孵化说明书,建仓后迁走;原 `argsig.md`)|
| `plan/layout.md` | 261 | ✅ **新增** |
| `plan/ci.md` | 280 | ✅ **新增** |
| `plan/api/README.md` | 361 | ✅ **+新增`top.md` 页** |
| `plan/api/io.md` | 236 | ✅ **新增**(样板)|
| `plan/api/top.md` | — | ✅ **新增(2026-10-23)**:顶层 `paddle` 命名空间契约,第一批约 80 个核心成员(创建/算子/归约/索引/逻辑/随机/激活/复数),素材 = `inventory.md` §3.1 抽查表;含 §3 index 语义参数标注表与 §6 本模块坑 |
| `plan/api/tensor.md` | — | ✅ **新增(2026-10-23)**:`paddle.Tensor` 类型契约(核心方法/属性/魔法方法/算子方法挂载机制/字符串索引 D14);上游来源 `tensor_patch_methods.py`/`generated_tensor_methods_patch.py`/`variable_index.py` 全部带 file:line |
| `plan/api/dtype-device.md` | — | ✅ **新增(2026-10-23)**:`paddle.dtype`/`paddle.device` 契约(dtype 常量一套枚举、place 值类型、默认 dtype 全局态、finfo/iinfo);与 Insight7 命名对齐(`foundations.md` §3.2/§3.6.1) |
| `plan/api/linalg.md` | — | ✅ **新增(2026-10-23)**:`paddle.linalg` 子模块契约(分解/范数/转置族);核实 `python/paddle/linalg` 目录不存在、`paddle.linalg` = `tensor/linalg.py` 再导出(`__init__.py:278`);`svd/lstsq/slogdet` 仅在子模块 |
| `plan/api/autograd.md` | — | ✅ **新增(2026-10-23)**:`paddle.autograd` 契约(backward/grad/no_grad 等);导出 re-export 自 `base/dygraph/base.py`(`__init__.py:15-21`),backward 在 `backward_mode.py:34`;no_grad 上下文语义待 P6 拍板 |
| `plan/api/scope.md` | — | ✅ **新增(2026-10-23)**:`paddle.scope` 契约——**上游无此 API,纯 Lua 设计**(`gc.md` §4 第 6 层,唯一用户可见的 gc 层);逃逸保守策略 + 默认阈值待 P6 实测 |
| `plan/api/nn.md` | — | ✅ **新增(2026-10-23)**:`paddle.nn` 契约(Layer 基类/容器/核心层 Linear·Conv·Embedding·损失);Embedding/CrossEntropyLoss 的 index 1-based 是 C4 对齐关键;`Module` 新框架待 P3 拍板 |
| `plan/api/nn-functional.md` | — | ✅ **新增(2026-10-23)**:`paddle.nn.functional` 契约(37 激活 + dropout/池化/归一化/损失函数);`_` in-place 变体随生成器;`dropout.training` 显式传参、`normalized_shape` 轴范围 1-based |
| `plan/api/nn-initializer.md` | — | ✅ **新增(2026-10-23)**:`paddle.nn.initializer` 契约(可调用对象 + Normal/Uniform/Xavier/Kaiming/Constant 等);随机数必须走 Paddle 生成器;旧 `*Initializer` 别名不搬 |
| `plan/api/optimizer.md` | — | ✅ **新增(2026-10-23)**:`paddle.optimizer` 契约(Optimizer 基类 + SGD/Momentum/Adam/AdamW + lr 调度器);`step()` 在 `backward()` 后 + `clear_grad()` 四行循环写死;weight_decay 语义 AdamW 解耦 vs Adam 耦合 |
| `plan/api/jit.md` | — | ✅ **新增(2026-10-23)**:`paddle.jit` 契约(load P8 / trace P15 / script P18);`load` 链 T-M0-17 实证(serializer.h:78);链接缺口 shim + Q-24(fc/oneDNN)已记录;save 不做(Lua 导出走 SaveTensor) |
| `plan/api/dataset.md` | — | ✅ **新增(2026-10-23)**:`paddle.dataset` 契约(12 子模块 + mnist/cifar 首批);上游 reader 生成器(`__all__=[]`)适配成 `io.Dataset`;MNIST label 1-based 是 M1 验收对齐点;IDX 解析需逐字节对拍 |
| `plan/api/vision.md` | — | ✅ **新增(2026-10-23)**:`paddle.vision` 契约(datasets 类/MNIST·FashionMNIST 首批 + models/transforms 分批);验证 `vision.datasets.MNIST` 是 `io.Dataset` 类(非 reader);图像后端按 §9.1 决策;ToTensor 是 Insight→Tensor 边界 |
| `plan/api/utils.md` | — | ✅ **新增(2026-10-23)**:`paddle.utils` 契约(download/dlpack/deprecated/run_check/require_version/try_import + **新增 fs**);**纠正 `api/README.md` 旧说法**(上游确有此模块,`utils/__init__.py:13-30`);`decorator_utils` 整层不移植(D35) |
| `plan/api/distributed.md` | — | ✅ **新增(2026-10-23)**:`paddle.distributed` 契约级文档(集合通信/parallel 环境/数据并行形态;⛔ 无环境,实现与验收挂起);rank 语义是 C4 唯一冲突候选,P17 拍板 |
| `plan/api/<其余 0 个模块>` | — | ⬜ 全部完成(除 amp 未排期无文档) |
| `plan/api/inventory.md` | 883 | ✅ **抽查表扩容(2026-10-24)**:§3.1 从 14 批(约 110 行)扩到 **34 批 / 268 行 `paddle.*` 成员**(第十五~三十四批,提交 8b1ea3a→3c3b6ea)。PYTHON 桶 328 个中核心成员**已全部覆盖**(创建/算子/归约/索引/逻辑/随机/激活/复数/三角/位运算/统计/线性代数/linalg 子模块/全局态/工具);剩余约 60 个 = in-place `_` 变体(随生成器批量覆盖)+ dtype 常量(dtype-device.md 已覆盖)+ 少量内部函数(标注放放),无独立抽查价值。**主线①核心抽查完成** |
| `plan/modules/README.md` | 70 | ✅ |
| `plan/modules/00-build.md` | 115 | ✅ |
| `plan/modules/01-c-abi.md` | 150 | ✅ |
| `plan/modules/02-binding.md` | 173 | ✅ |
| `plan/modules/03-codegen.md` | 168 | ✅ |
| `plan/modules/04-packaging.md` | 96 | ✅ |
| `plan/modules/05-tensor.md` | 156 | ✅ |
| `plan/modules/06-autograd.md` | 147 | ✅ |
| `plan/modules/07-serialization.md` | 126 | ✅ |
| `plan/modules/08-jit-infer.md` | 115 | ✅ |
| `plan/modules/09-nn.md` | 360 | ✅ |
| `plan/modules/10-optimizer.md` | 135 | ✅ |
| `plan/modules/11-io.md` | 131 | ✅ |
| `plan/modules/12-dataset-vision.md` | 129 | ✅ |
| `plan/modules/13-lanes.md` | 163 | ✅ |
| `plan/modules/14-gc.md` | 145 | ✅ |
| `plan/modules/15-to-static.md` | 131 | ✅ |
| `plan/modules/16-cpp-extension.md` | 141 | ✅ |
| `plan/modules/17-distributed.md` | 98 | ✅ |
| `plan/modules/18-script.md` | 178 | ✅ |

### 5.3 `process/`

| 文档 | 行数 | 状态 |
|---|---|---|
| `process/status.md` | 本文件 | ✅ |
| `process/tasks.md` | 137 | ✅ |
| `process/conventions.md` | 314 | ✅ |
| `process/decisions.md` | 250 | ✅ |
| `process/open-questions.md` | 224 | ✅ |

### 5.4 `research/`

| 文档 | 行数 | 状态 |
|---|---|---|
| `research/feasibility.md` | 464 | ✅ |
| `research/architecture.md` | 251 | ✅ |
| `research/gc.md` | 417 | ✅ |
| `research/dataloader.md` | 380 | ✅ |
| `research/reuse.md` | 307 | ✅ |
| `research/to-static.md` | 239 | ✅ |
| `research/ecosystem.md` | 213 | ✅ **新增**(生态构想与顺序;构想记录,非承诺)|

**论证阶段文档已齐(约 8800 行)。G0 未通过之前不新增论证文档,只修正已有的。**

---

## 5.5 阶段进度(P0–P18)

> 顺序、开工条件与完工判据见 `plan/roadmap.md`;每阶段怎么做见 `plan/modules/`。

| 阶段 | 模块 | 状态 |
|---|---|---|
| P0 | 无 Python 构建 | ✅ **已验证通过(2026-10-22)** 编译成功 + `egr::Backward` 冒烟数值与手算一致(见 `process/m0-report.md`)。注:冒烟与手算对拍,Python 端逐位对拍未做(本构建即无 Python;如需可另建 WITH_PYTHON=ON 构建对拍,列为可选) |
| P1 | C ABI 中间层 | ✅ **已完成(2026-10-24)** 2.1 全段(paddle_c.h/status/tensor/autograd/迷你训练/device/jit),T-M1-05 DONE |
| P2 | sol2 绑定层 | ✅ **已完成(2026-10-24)** 2.2 全段(module/error/tensor_binding/slice),SOL_SMOKE PASS,T-M1-06/07 DONE |
| P3 | 算子代码生成 | ✅ **已完成(2026-10-25)** 2.3 全段(yaml_subset/三算子/全量 529 ops/regen-diff CI/emit_sol),coverage 98.0% ≥ 95%,T-M1-08/09 DONE |
| P4 | 构建与打包 | ✅ **已完成** 2.4(CMakeLists/rockspecs),见 plan/modules/04-packaging.md |
| P5 | `paddle.Tensor` | ✅ **已完成** 2.5(tensor.lua: METHODS/切片/工厂),TENSOR_SMOKE PASS |
| P6 | 自动微分与生命周期 | ✅ **已完成(2026-10-25)** 2.6 全段(backward/grad/no_grad/scope/memory_allocated),06-autograd.md §5 七项验收全过,T-M1-10 DONE |
| P7 | 序列化 | ✅ **已完成(2026-10-25)** 2.7 单张量 save/load(D19),SERIALIZATION_SMOKE PASS,T-M1-15 DONE;state_dict 接线归 M2 |
| P8 | `jit::Layer` 推理 ★ | ✅ **已完成(2026-10-25)** 2.8 全链路(paddle.jit.load),JIT_SMOKE PASS,Q-24 翻案 + patch 0002,T-M1-17 DONE;残留 Q-25(宿主退出竞态) |
| P9 | `paddle.nn` | ✅ **已完成(2026-10-26)** 2.9 全段(Layer 基类/Linear/functional 49/层类 40+/容器),NN_* 5 smoke 全绿,T-M1-11/12 DONE |
| P10 | `paddle.optimizer` | ✅ **已完成(2026-10-26)** 2.10(SGD/Adam,组合基础算子 + 核公式直抄),OPTIMIZER_SMOKE PASS(18 断言),T-M1-13 DONE |
| P11 | `paddle.io`(单 worker) | ✅ **已完成(2026-10-26)** 2.11(Dataset/Sampler/DataLoader,Insight choice shuffle),IO_SMOKE PASS(55 断言),T-M1-14 DONE |
| — | **M1 验收:MNIST** | ✅ **已通过(2026-10-27)** `lua examples/mnist.lua` 2 epoch test accuracy **0.9869 > 0.95**,G2 闸门打开,WORKPLAN 蓝点 → 3.M2 |
| P12 | dataset + vision | ✅ **已完成(2026-10-28)** 3.1 全段(MNIST/FashionMNIST/Cifar10 + transforms + utils.download),VISION_*_SMOKE + UTILS_DOWNLOAD_SMOKE PASS |
| P13 | Lanes 多 worker | ✅ **已完成(2026-10-29)** 3.2 全段(registry 句柄表 + Lanes worker + Linda),LANES_DATALOADER_SMOKE PASS(21 断言);**3.4 P13 吞吐 3.07x ≥ 3x 验收(2026-10-31)** |
| P14 | GC 九层机制 | ✅ **已完成(2026-10-29)** 3.3 全段(九层全部落地,`__close` 不做),GC_SMOKE 18 + GC_TRAIN_SMOKE 5 PASS |
| — | **M2 验收:CIFAR** | ✅ **已通过(2026-10-31)** P12 判据经人放宽 0.78,第四跑 0.7886 > 0.78(Python 官方参考 0.7613 证伪 0.80 可及性;最优 0.7943);P13 修两处后吞吐 3.07x ≥ 3x。**G3 闸门打开,WORKPLAN 蓝点 → 4.M3** |
| P15 | 静态图 trace 模式 | 🟡 **P15-A(推理先行)验收 3/6 PASS(2026-11-02)** —— ResNet18 trace 前向逐位一致 + Python `jit.load` 读回推理一致(atol 1e-5)+ item 门 + trace 耗时 < 10×;训练态与显存对比留 P15-B。详见 T-M3-01 |
| P16 | cpp_extension | ✅ **本机范围 DONE(2026-11-02)** —— 加载/执行/Lua face/签名查询/EAGER 反向/缓存失效/ABI 守卫全通;余 CUDA(无 GPU)/Linux(无环境)/double-grad map |
| P17 | distributed | ⬜ ⚠️ 当前环境无法验收 |
| P18 | script 模式 | ⬜ |

---

## 6. 变更日志

| 日期 | 变更 |
|---|---|
| 2026-11-26 | **✅ `require "paddle"` 零 stderr(T-FIX-01)** —— 用户在 REPL 发现 Lua 侧多两行 GLOG 输出而 Python `import paddle` 没有。两处独立根因:① `pd_init_once` 只调 `InitMemoryMethod`/`InitDevices`,没调 `InitGLOG`(Python 走 `fluid/platform/init.cc:428`)→ 前缀 "Logging before InitGoogleLogging()";② `csrc/capi/tensor.cc` 的 `copy_into<T>` 用 deprecated `t->mutable_data<T>()`(2.3 起 `tensor.cc:198` 打 `LOG(WARNING)`)→ 改直接用调用方 `paddle::experimental::empty`(`api.h:384`)已分配的 `t->data<T>()`(`tensor.h:379`),顺带消掉一次重复分配。重编遇 VS 组件更新(MSVC 14.50→14.52,CMakeCache 的 cl/link 路径失效)→ 清缓存 + vcvars64 + `set PADDLE_ROOT` reconfigure;顺手修 `FindLibPaddle.cmake:191` 的 `\\c` 非法转义(CMake 3.31 会报 Syntax error)。验证:REPL 只输出 `VALUE_OK 1 7`、零 stderr;TENSOR/REQUIRE smoke + 174 示例全绿 |
| 2026-11-26 | **✅ doctest 假绿更正 + 第七轮修复:174/174 真实全过** —— 第六轮报的「174/174 ALL PASS」是**假绿**:`check_doc_examples.lua --run` 的 `os.execute` 返回值判断在 Lua 5.1/LuaJIT 下恒真(返回数字,`not 0 == false`),修复检测(`code == true or code == 0`)后真实 **144/174**。逐个修真失败:① `run_docex_check.bat` 补 Insight7 **源码**路径(`bindings/lua` 有 insight.lua,build 目录只有 DLL),且放默认路径**之后**(前置会遮蔽正式 argrule —— Insight7 vendored 版缺未知键校验 → nn_layers_smoke #33 红;正式版在 `C:\ProgramData\chocolatey\share\lua\5.1\argrule`);② `lua/paddle/init.lua` 加 `M.init()`(require 后 memory_method_ 未初始化,开箱即用必需);③ **实现 bug 2 个**:`add_bias` 对 1D 的 unsqueezed 4 维输入传 ndim=1 → **Conv1D 静默通道错位**(广播碰巧通过)/Conv1DTranspose 直接 broadcast 报错(改 ndim=2);`F.layer_norm` 单轴 `normalized_shape=n` 误算 `begin_axis=n-1`(n 是**末维 size 不是轴号**,改 `#x:shape()-1`,对拍 norm.py:421);④ **Penlight 继承对齐(用户点名)**:`class(nn.Layer)`+`self:super()` 实测可用(pl.class 调父类 `_class_init` 重接 __index/__newindex),Layer 示例弃 `nn.Layer:extend()`(pl.class 无此方法),生成页同步;LayerList/Sequential 的 `:extend()` 是列表业务方法保留;⑤ concat 示例注释 `{2,4}`→`{4,2}`(axis 默认第一维,1-based);⑥ autograd 示例显式 `set_stop_gradient(false)`(Lua 侧 pd_op_full 默认 true vs Python ones 默认 False,记 open-questions)。**回归**:NN_LAYERS_SMOKE 87 + NN_FUNCTIONAL_SMOKE 107 全绿;lint_51 19 文件全绿;170 API 页 + 196 站点页 regen 同步;死链 39928 全解析。**余项**:用户部署验收 |
| 2026-11-25 | **✅ 文档站对齐官方:每 API 一页 + 搜索 + 树形侧边栏 + 174 示例 100% 覆盖(T-DOC-02 续,九笔 88d4073→92697fc)** —— 用户细看官网后的结构化反馈逐条落地:① **每算子独立页**(官方 `{op}_cn.html` 一算子一页)→ gen_api_docs 重构:**170 API 页**(函数每函数一页;类每类一页聚合 rule 方法,如 Optimizer 页含 _init/step/clear_grad,对齐官方类文档)+ 10 模块 Overview;② **搜索**(官方 Sphinx searchbox)→ `assets/search-index.js`(196 条)+ 顶部搜索框 + Ctrl+K,纯 JS 零 CDN;③ **主题手感** → 树形侧边栏(`<details>` 折叠,当前路径自动展开)+ 右侧本页目录 + 面包屑 + 上下页;④ **示例 + doctest**(官方 COPY-FROM + xdoctest)→ `tools/doc_examples/<ex_dir>/<slug>.lua` 每 API 一个**可执行片段**(页面「代码示例」节单一来源),`tools/ci/check_doc_examples.lua` **两模式**(parse 挂 l0.yml;`--run` luajit 子进程真实执行,本地 `build-test/dl-deps/run_docex_check.bat`),**174/174 真实执行 ALL PASS**(最强反幻觉证明——猜的参数名全被执行验证);⑤ **修真 bug 4 个**:gen_api_docs 形态 B var 错配(not_equal 自始缺失/equal 系张冠李戴);签名 paddle:equal→paddle.equal;**跨大小写泄漏**(functional.relu 误嵌 nn.ReLU 层示例,Windows 大小写不敏感,Linux CI 会 regen 漂移)→ 示例按模块子目录;**命名空间**(层类页 paddle.Conv2D→paddle.nn.Conv2D);新增 Layer/Sequential/LayerList/LayerDict 4 页。⑥ 修反幻觉残留:ReLU 示例误用未绑定索引赋值抓掉。站点 **196 页/39000+ 链接全解析**。不复刻 PyTorch 迁移/生态产品页(用户明确)。**余项**:用户部署验收 + 视觉细节长尾 |
| 2026-11-25 | **✅ paddle.lua 官网(文档站)建成 + API 参考自动生成(T-DOC-02,用户布置)** —— **调研核实**(web_fetch 官网实读):Paddle 官网 = Sphinx + reST + docstring autodoc(源在 PaddlePaddle/docs 独立仓),**我方不复刻 Sphinx**,选型**纯 Lua 静态站**(零 Python/JS/CDN,合 C9 精神)。**落地**:`docs/web/`(src→site,30 页):① `tools/gen/gen_api_docs.lua` —— **API 参考自动生成**(扫 argrule schema 的 `doc=` 字段,对应 Paddle「docstring→autodoc」),**五种 rule 形态全支持**(内联/变量/una·bin 生成器/`Cls._init` 类生成器/`return rule{}` 工厂),128+ 条目;top_ops/functional/optimizer/io/jit/utils/vision×3/nn layers×7 全覆盖;**实测坑 2**:Lua pattern `rule?` 是 `rul`+`e?` 非"rule 可选"(vars 收集静默空→双 pattern 取早修复);② `tools/gen/gen_site.lua` —— markdown→纯静态 HTML 全特性解析(标题/表格/代码块/递归列表/blockquote/行内);**实测坑 2**:Lua 5.1 pattern 对 `\0` 占位符不匹配(行内 code 全丢)→ 改 `\1n\2`;侧边栏子目录页需 `../`×depth 前缀(570 死链→0);③ `tools/ci/check_site_links.lua` 死链门(**1010 链接全解析**);④ 手写页:Tensor/autograd/nn 总览/Insight7/安装/MNIST+CIFAR 教程;**反幻觉自纠**一处(datassets index 示例初稿编了 `backend` 参数,核对后删);⑤ 产物 commit 进仓库 → **用户部署零构建**;⑥ AGENTS.md §6 登记 docs/web + 三工具。提交 88d4073 + 本轮。**余项**:dtype/device/serialization/gc/scope 手写页 + CI 挂 gen_site 链 + 用户部署验收 |
| 2026-11-02 | **✅ metrics-lua Bleu + SSIM 评估留后(4.4)** —— metrics-lua 第五批(118e8fa 已推送,40 断言)**Bleu{n_gram=4, smooth=false}**(text.lua,纯 Lua 字符串处理零新算子):语料级 BLEU 累积句子对,n-gram precision 逐句 clip + brevity penalty exp(1-ref/hyp) + 均匀权重;smooth=false 任一阶 0 match → 0,smooth=true 零匹配阶用 1/denom(Chen & Cherry method 1)。**SMOKE 35→40 断言全过**(完美 1.0、no-smooth 0.0、smoothed 0.3303164、BP 0.223130、compute-before-update 报错;手算对拍,断言期望舍入偏差改用精确值)。rockspec 补 aggregate/image/retrieval/text 四模块。**SSIM → 留后**:需 Gaussian 卷积,公开 API 无 conv2d(functional 未导出),需先补 conv2d 边际成本高,M3 结转。**4.4 状态**:metrics 19/20 + BLEU,ocean 骨架 + 双模式全实证 |
| 2026-11-02 | **✅ ocean Keras 模式端到端(4.4)** —— 新增 `tools/smoke/ocean_keras_smoke.lua`(ocean-lua `2c8c59c` 已推送,6 断言):Keras quick-prototype 路径(prepare + fit{loader,epochs,val_loader})全链路实证。**设计补全**:Model:fit 增 val_loader + 返回 trainer;默认 training_step log train_loss、validation_step log val_loss + 喂 MetricCollection;Trainer:_run_validation 末尾 compute 配置 metrics(log_dict → `val_<name>`,`epoch 边界 reset`)← Keras 验证指标上报关键;fit_trainer 钩子。**SMOKE PASS**:prepare 装配、MNIST 子集 2000 样本 1 epoch train_loss 记录、val_acc 0.586>0.5 + val_loss 上报、小回归(Linear 4→1 SGD)loss 下降 1→2;回归 ocean_smoke 26 断言 PASS。**实测坑 4**:`require("ocean.trainer")` 直接返回类(.Trainer 是 nil);Keras 默认 training_step 原不 log loss;子集 1 epoch val_acc 阈值 0.9 是写错(收窄 >0.5,收敛判据由 ocean_mnist_smoke 全量覆盖);回归数据 x 维 2 vs Linear 4 输入不匹配。lint 全绿。**ocean 双模式(Lightning acc>0.95 + Keras 全链路)全面实证,4.4 骨架 DONE**。**下一步 = metrics SSIM/BLEU 评估或收 4.4 结转** |
| 2026-11-02 | **✅ ocean MNIST 端到端验收(4.4)** —— 新增 `tools/smoke/ocean_mnist_smoke.lua`:ocean.Model 子类 Lightning hooks + Trainer:fit 2 epoch 训练 LeNet 风格网络,数据管线**全走 paddle-lua 公开 API**(paddle.io.TensorDataset/DataLoader + paddle.nn.Sequential/Conv2D/CrossEntropyLoss + paddle.optimizer.Adam)。**SMOKE PASS(5 断言,acc 0.9810 > 0.95)+ train/val loss 收敛 + 2 epoch**,镜像 M1 判据走 ocean 路径实证成功(首跑 acc 0.9852,重跑因随机种子 0.9810,两次均 >> 0.95)。**实测坑**:trainer 方法一律冒号调用(last smoke 第 2 处点号笔误)。lint_51 绿。**提交**:ocean-lua 661f746 推送。**4.4 ocean-lua 骨架 + 端到端验收齐活** |
| 2026-11-02 | **✅ ocean-lua 建仓 + 首批(4.4,三仓库切分 D11 完成)** —— **`E:\code\ocean-lua` 独立仓库创建并推送**(gh repo create PlumBlossomMaid/ocean-lua --source . --push,首次提交 b631e0a,12 文件 1579 行)。**三层分离**(accelerators.lua):Accelerator/Strategy/Precision 工厂(cpu/cuda、single_device、fp32/amp_o1,实例透传按方法存在性判据)。**Logger 3 个**(loggers.lua):MemoryLogger(累积 + epoch_metric/history 供 EarlyStopping)/ CSVLogger(字母序确定性列、close 折 header 到前)/ ConsoleLogger;MetricValue 归一 Tensor/数字→Lua number(f32 LE 字节)。**Callback 8 个**(callbacks.lua):ModelCheckpoint/EarlyStopping/LRMonitor/ProgressBar/Timer/GradAccum/ModelSummary/RichLog,基类全钩子 no-op。**双模式 Model**(model.lua):Lightning hooks(training_step/config_optimizers)+ Keras prepare/fit;train/eval/parameters/state_dict 透传 paddle.nn.Layer;save/load 逐 tensor(M1 paddle.save 单 tensor 限制)。**Trainer**(trainer.lua):fit/validate/test/predict 循环 + 钩子调度 + grad_accum + log 转发 + monitor_value。DataModule 薄装配。**OCEAN_SMOKE PASS(26 断言)**:三层工厂、3 logger、Keras 装配、Lightning fit loss 下降(epoch1→3)、EarlyStopping 触发(patience=2 提前停)、DataModule、save/load 往返;lint_51 全绿。**实测坑 6**:pl.class 实例判据改方法存在性;DataLoader:iter() 双值 → `for _, batch in ...`;`_should_stop` 字段遮方法 → 改 stop_training;`model:eval then` 5.1 含糊语法;`paddle.save{obj,path}` 表调用;num_parameters 用 named_parameters 迭代器。**M3 范围进度**:Model✅ Trainer✅ DataModule✅ Callbacks 8✅ Loggers 3✅ 三层✅。**下一步 = ocean MNIST 端到端验收**;metrics 余 SSIM/BLEU |
| 2026-11-02 | **✅ metrics-lua 第四批 + concat(4.4,跨仓库)** —— metrics-lua 补 **CatMetric{axis}**(aggregate.lua:update 收集 tensor 到 Lua 表列表,compute 沿 1-based axis 拼接,torchmetrics 语义,axis 默认 1 = 第一维,对齐 torchmetrics axis=0);paddle-lua 顶层层补 **concat{x, axis}**(契约层包装生成物,x = 1-based 张量表,axis 标量 1-based 生成物转 -1)。**METRICS_SMOKE 33→35 断言全 PASS**(3x[2] 拼接 -> [1..6] 逐字节、reset 后 [9,8] 复用),lint_51 全绿。**实测坑**:f32_at(s, idx) 的 idx 是**字节索引**不是元素索引(逐 float 需 `(i-1)*4+1`);CatMetric 状态用 Lua 表不进 add_state(表默认值跨实例共享污染 + reset 需整表替换)。**提交**:metrics-lua 05232c3、paddle-lua 5a7b423 已推送。**下一步 = ocean-lua 开工(4.4 后半)** |
| 2026-11-02 | **✅ metrics-lua 第三批 + 顶层层第三批(4.4,跨仓库)** —— metrics-lua 补 **RetrievalMetric 基类**(retrieval.lua,update 只替换最新 (preds,target) 对 —— torchmetrics retrieval 语义,免 concat;compute 对最新样本算)+ **AUROC/AveragePrecision/MRR/NDCG**;paddle-lua 顶层层补 **第三批 5 算子**(unsqueeze/less_than/greater_equal/less_equal/not_equal)。**AUROC** 用降序 rank 外积向量化:`unsqueeze(score,axis=2)→[n,1]` 广播 `less_than→[n,n]`,`rank[i]=#{preds[j]>preds[i]}+1`(降序秩),Mann-Whitney 换算 `auc_num = n·n_pos − Σr_pos + n_pos − n_pos(n_pos+1)/2`;**AP/MRR/NDCG** 用 Lua 循环(desc_context 的 table.sort + `dcg_gain=2^rel−1`;无 tie 简化已注明)。**METRICS_SMOKE 26→33 断言全 PASS**(AUROC=1.0 完美/0.5 随机、AP 完美 1.0、MRR rank1=1.0/rank2=0.5、NDCG 完美 1.0/partial 0.6509),top_ops_smoke 回归 26 PASS,lint_51 全绿。**实测坑**:断言 #29 常数手算舍入偏差(0.6511 vs 真值 0.65092092981,超 1e-5 容差)→ 改精确 double 期望 0.6509209(实际 float32 0.65092092752457);argsort 双输出(排序值+1-based indices INT64),argrule 回调 return 多值透传;unsqueeze 标量 axis 需包 IntArray 表。**提交**:metrics-lua eb7e9ca、paddle-lua 5d9c0b2 已推送。**下一步 = ocean-lua 开工**;metrics-lua 余 CatMetric/SSIM/BLEU 留后 |
| 2026-11-02 | **✅ metrics-lua 第二批 + 顶层层第二批(4.4,跨仓库)** —— metrics-lua 补 **MeanMetric/SumMetric**(aggregate.lua,收 tensor 或标量)+ **PearsonCorrCoef**(n·Σ 增量公式,n=4 完美相关 r=1.0)+ **ConfusionMatrix{num_classes}**(逐对计数累加 [C,C],免 matmul/unsqueeze,CM[1,1]/[2,2]/[3,3] 逐元素)+ **多类 Accuracy**(argmax axis=2 每行类标 + target cast int32,dtype 对齐)+ **PSNR**(20·log10(MAX)−10·log10(MSE),MSE=0.5 → 3.0103);paddle-lua 顶层层补 **第二批 7 算子**(argmax/argsort/topk/multiply/log/log10/stack,契约模式延续)。**METRICS_SMOKE 18→26 断言全 PASS**(多类 0.75、Pearson 1.0、Mean 3、Sum 6、PSNR 3.0103),top_ops_smoke 回归 26 PASS。**实测坑 5**:argmax 返回 1-based INT64(8B/元素读字节);equal 同 dtype 要求(type_promotion 报错);multiclass total 用比较后 pred 的 numel(否则 3/12=0.25 陷阱);CM(3,3) row-major byte=33;SumMetric 标量包 full。**提交**:metrics-lua 93bffad、paddle-lua f0b9456 已推送。**下一步 = AUROC/AP/MRR/NDCG(检索排序)** |
| 2026-11-02 | **✅ metrics-lua 建仓 + 首批 8 指标(4.4,跨仓库)** —— **`E:\code\metrics-lua` 独立仓库创建并推送**(`gh repo create PlumBlossomMaid/metrics-lua --public --push`,首次提交 41098f8,10 文件 905 行)。**Metric 基类**(pl.class)+ **add_state 声明式状态机**(`add_state{name, default, dist_reduce_fx}` 实例化 self.<name>,update 重新赋值 / compute 读 / reset 还原 / score 一次性,torchmetrics 语义);**classification.lua**(Accuracy 阈值化/精确计数 + Precision/Recall/F1 binary tp/fp/fn eps 防除零);**regression.lua**(MAE/MSE/RMSE/R2,R2 用中心化残差增量公式 center=True);**collection.lua**(MetricCollection:广播 update/reset、确定性 compute/log_dict + keys/values/get = Ocean log_dict 对接点)。**METRICS_SMOKE PASS(18 断言)** 全手算对拍(Accuracy 1.0→7/8、P/R/F1 0.5、MAE 2.0、MSE 4.0、RMSE 2.0、R2 1.0/0.0、collection、reset→NaN)。**实测坑 4**:顶层层首批比较算子只收 Tensor 对 → 标量升 `[1]` tensor;target 判正误用 threshold 恒假 → `equal{target, one}`;Lua pairs 无序 → collection keys 排序;0/0=NaN 用 f32 位模式断言。lint 全绿。**余 12 指标**(AUROC/AP/ConfusionMatrix/PSNR/SSIM/MRR/NDCG/BLEU/MeanMetric/SumMetric/CatMetric + 多类 Accuracy),部分需顶层层补算子(argmax/topk)。**下一步 = 余下标 + 顶层层补充** |
| 2026-11-02 | **✅ 顶层层首批落地(4.4 metrics-lua 前置)** —— **实测发现 top.md §2 契约的 `paddle.zeros/cast/sum/...` 在顶层从未接线**(全 nil,只有 `paddle_core.pd_op_*` C ABI 与 `_ops/*` 生成物);metrics-lua "只能调公开 API"(overview §1)直接撞墙。新增 `lua/paddle/top_ops.lua`(手写契约层):包装 `_ops` 生成物,补两件缺漏 —— **dtype 字符串→枚举**(`dtype.to_pd_dtype`;实测 `pd_op_cast(t,"int32")` 崩、枚举才行)+ **IntArray 标量→表**(实测 `pd_op_sum(x,0)` 崩,sol 收 `std::vector<int64_t>`)。首批 15 个(zeros/ones/full/cast/equal/greater_than/sum/mean/abs/sqrt/square/subtract/divide/maximum/minimum),argrule 表调用契约束,1-based axis 由生成物转。init.lua eager 挂载。**TOP_OPS_SMOKE PASS(26 断言)**,回归 require/tensor/ops PASS + lint 绿。**实测坑**:dtype() 返回枚举整数非名字;全量 sum 返回 0-d(ndim()=0);lint 抓 5.1 换行含糊语法;sol2 方法 `.shape()` 崩而 `:shape()` 正常(正式代码一律冒号)。**下一步 = 创建 `E:\code\metrics-lua` 仓库**(首个消费者 paddle.zeros 等) |
| 2026-11-02 | **✅ P16 cpp_extension 本机范围收口(4.M3 内推进)** —— **验收⑤⑥ 达成**:① **改源码后缓存失效**:缓存键 = md5(name + paddle 版本 + build 路径 + **编译器标识(vcvars 路径)** + 每源文件 md5 + defines);改一行 → key 变 → 重编(行为/DLL 路径变)+ stale DLL 清理;② **不匹配编译器 ABI 守卫**:load 前读产物 DLL 的 PE `MajorLinkerVersion`(MSVC=14/MinGW=2,e_lfanew+26 偏移),与宿主 `paddle_core.dll` 对比,家族不同 → 可操作 Lua error,绝不交给 LoadLibrary(崩无线索)。**两个管线根因修复(实测)**:编译多命令 `&&` 拼接在 `cmd /c "..."` 内被 vcvars 路径嵌套引号打断(后续命令逃逸,exit 255 空 log)→ 改临时 .cmd 批处理脚本逐行执行;stale cleanup 的 `dir /b` 行尾 `\r` 致 os.remove 失败 → `gsub("\r$","")`。**smoke_cpp_extension 扩到 18 断言**(scale op 2.0f→3.0f 改一行 → 重编 + 从未加载 stale DLL 清理;patch 副本 14→2 → `_check_abi` 拒绝),回归 smoke_custom_backward(11)+ smoke_custom_relu(2)+ regen_diff + lint 全绿。**P16 余项**(环境缺):CUDA 反向 / Linux / double-grad map。**下一步 = 4.4 metrics-lua / ocean-lua 开工** |
| 2026-11-02 | **✅ P15-A(推理先行)验收完成 3/6(蓝点 4.M3 内推进)** —— ResNet18 trace 验收:**① 前向逐位一致**(`resnet18_trace_smoke.lua` 5 断言,`traced(x)==eager(x)` / `traced(x2)==eager(x2)` 均逐位,trace 0.041s < 10×);**② Python 读回一致**(`py_resnet_readback.py`,`paddle.jit.load` 读回推理 max|diff|=3.8e-6 ≤ 1e-5 —— 跨构建 roundoff 判据,Python 自身 dyn vs static 逐位一致已实证);**③ 三个根因修复**(全实测):feed 句柄 use-after-free(`pd_tensor_retain`)、`value_of` handle→impl 作 key(sol 按值传参新 shell 致永久 miss + GC 地址复用误命中)、`BatchNormOp` native crash(`TRACE_CLS_OVERRIDE`→`batch_norm_`)。**④ 门槛实测**:ResNet18 用到的 conv/bn/pool/adaptive/linear 全过生成器 trace_form 门槛。留 P15-B:训练态 trace + 显存对比。**下一步**:P16 cpp_extension 或 P15-B |
| 2026-10-31 | **✅ G3 闸门通过,M2 验收完成(3.4,蓝点 → 4.M3)** —— **P12**:CIFAR-10 ResNet18 10-epoch test accuracy 判据经用户 2026-10-30 拍板由 80% 放宽到 **78%**(官方 Python Paddle 3.5.0.dev 同配方参考仅 **0.7613** —— 证伪 0.80 对无预训练 ImageNet 结构 ResNet18(conv1 7x7 s2,32x32→8x8)本身不可达;四跑 Lua 0.7905/0.7943/0.7559/0.7886,最优 0.7943,第四跑 0.7886 > 0.78 达标,lua 侧反优于 Python 参考 → **无绑定性能缺陷**)。**P13**:DataLoader num_workers=4 吞吐 3× —— 修两处后 **nw=0=4.5 / nw=4=13.8 = 3.07x ≥ 3x 达标**:① `io.lua _WORKER_STOP_TIMEOUT` 5→120s(worker 冷启动构造 Cifar10(150MB 归档纯 Lua pickle 解析 + DLPack)需 ~7s,5s 超时误杀首响应;真错误仍走 {batch_no,err} 路径,放宽只放松首响应等待);② 设 `OMP_NUM_THREADS=1`(P13 根因 = Insight7 backends/cpu kernel 满布 `#pragma omp parallel for`,4 Lanes worker × OMP 线程风暴;OMP=1 让 Lanes 成为唯一并行层,三组探针交叉验证:纯 Lua / pd_op_full 在 1/2/4 lane 完美线性,唯独 Cifar10 get 路径多 lane 倒退 16.31→18.76→44.31s)。**公平性瑕疵如实标注**:nw=0 段用 train_ds(重增强 RandomCrop+Flip)而 nw=4 段用 cifar_factory(仅 Normalize+ToTensor),"nw=4 活更轻"成分——所以 3.07x 是验收值不是纯并行加速比。脚本外加逃生门 `CIFAR_TP_ONLY=1`(跳过 3.7h 重训直达 P13)。**Momentum 优化器补齐**(optimizer.lua + smoke 25 断言,会话前完成一并提交)。**下一步 = 4.M3** |
| 2026-10-27 | **3.0 前置:Insight7 axis 改 1-based 完成(跨仓库,insight7 `647af07` 已推送)** —— 开工前核实发现 foundations §3.4(2026-08-03)现状表已过时:native 层 `lua_axis_to_cpp`(insight_lua.cpp:408)早已统一转换,reduction/manipulation/fft/argsort/sort/topk/slice 全族用户侧**已 1-based**;实际漏网 3 处已全修:**① gather/scatter/scatter_add/scatter_reduce**(indexing.lua `dim_to_lua` **+1** 与 native **-1** 互相抵消 → 净 0-based,删 Lua 侧移位直通 native);**② take**(native 直绑 `&ins::take` 绕过转换 → 包 `lua_optional_axis_to_cpp`);**③ gradient**(`axis.value()` 未转换 → 包 `lua_axis_to_cpp`,insight_lua.cpp:1487)。测试补固(harnch 39 断言全绿):`sum(a,1)=[5,7,9]`(第 1 维,与 Julia `sum(a,dims=1)` 一致)、`axis=0` 报错(D13 兑现)、负数轴 `-1` 保持、gather 值序证明 `dim=1`=axis 0。**P12 transforms 前置条件满足。下一步 = 3.1 dataset+vision 本体(Q-08 已查:Paddle 无现成 HTTP 客户端可绑,走 §9.1 决策②)**,详见 WORKPLAN 3.0 节点与 foundations §3.4 |
| 2026-10-27 | **✅ G2 闸门通过,M1 验收完成(2.12,蓝点 → 3.M2)** —— `examples/mnist.lua`(验收载体)2 epoch test accuracy **0.9869(9869/10000)> 0.95**(epoch 1 loss 0.1716 / epoch 2 loss 0.0454)。**数据管线**:`from_host_bytes` 新增 sol 绑定(tensor_binding.cc,C ABI `pd_tensor_from_host_buffer` paddle_c.h:128)一次性整块导入 60000x784 UINT8 → cast F32 → scale(2/255,-1,1)(mnist.py:73-75);label 0-9 → +1 得 1-10(C4)。**三个根因全实证修复**:① **生成器 in-place predefined_out 缺口**(emit_capi.lua):yaml `inplace:` 标注 AND 单输出 AND **op 名 `_inplace$` 结尾**(gaussian_inplace/uniform_inplace)才追加 `paddle::make_optional(&x_ip) /* predefined_out */`——不加则内核分配新输出、原参数恒 Constant(0)(loss 钉在 ln10,探针 8);**asin 等一元算子的 inplace 标注只是内核 buffer 复用,绝不能加**(扩大化会静默改写输入→0xC0000005,探针);② **初始化须 no_grad**(layer.lua):gaussian_inplace 带自身反向节点(ops.yaml:2564 backward: gaussian_inplace_grad),has_grad 下挂进 autograd 图,backward 崩 "TensorWrappers do not exist"(backward.cc:215,探针 9→探针 10 loss 下降实证);③ **显式 GC**:LuaJIT 默认 GC 阈值不回收逐 batch 累积的 LuaTensor shell → C 侧 ~300 batch 堆崩 0xC0000005(探针 11),每 100 batch `collectgarbage("collect")` 后 938 batch 全跑完(探针 12)。**遗留(不阻塞)**:smoke_capi EXE 目标 LNK2001(test_c_only.c 无 main,全量构建时处理);nn.initializer 未落地(MNIST 用用户侧显式 gaussian 初始化,文件头注释)。**下一步 = 3. M2:3.1.0 API 设计 + 3.0 前置 Insight7 axis 1-based** |
| 2026-10-26 | **2.11 paddle.io(单 worker)完成(蓝点 → 2.12)** —— `lua/paddle/io.lua`(723 行)Dataset(Dataset/IterableDataset/TensorDataset/ConcatDataset/Subset/random_split)+ Sampler(Sequence/Random/WeightedRandom/Batch)+ DataLoader + default_collate,全部 argrule 包装。**shuffle RNG = Insight7 choice(用户定案:固定种子与 numpy 2.4.6 逐位一致),播种 = 构造期一次、epoch 间继续流(numpy 全局流语义)**。**1-based 全链路(C4)**:Dataset:get/采样器输出/Subset.indices/weights 全 1-based,Insight choice 0-based 值在采样层 +1;`pd_op_randperm` 有 `returns_index={1}` → C ABI 层 pd_idx_plus1,random_split 直接可用。**构造互斥前置 _init**(reader.py 同款);**default_collate**:数字→Tensor、Tensor→pd_op_stack 沿新轴 0(**直接调 C ABI axis=0,不经过 _ops/stack.lua wrapper**)、多返回→pl.List、map 保键、string 裸表。**IO_SMOKE PASS(55 断言)**:seed=42 diag 逐位对拍(seq/rand/replace/weighted/batch/drop_last)+ 1-based 迭代 + break 重开 + num_workers>0 报错 + IterableDataset + ConcatDataset/Subset/BatchSampler + REQUIRE/OPTIMIZER 回归 + lint 全绿。**踩坑(实测 4)**:① pl.class `super` 是 call_ctor 临时注入(继承链有 `_init` 才注入,用后即清)——Dataset/Sampler/DataLoader 基类无 `_init`,8 处 `self:super()` 全报 nil → 删;② collate 前向引用(collate_sample 引用后定义的 default_collate → 全局 nil,删包装直接自递归);③ **Insight7 本地 Lua 绑定链陈旧**(dll 副本陷阱的 Lua 镜像):`build/bindings/lua/_insight.dll`(10-19)+ `build/backends/cpu/insight_cpu_backend.dll`(10-18)都在 numpy 对齐前,Python 侧 10-26 新 backend 只 POST_BUILD 到 bindings/python/insight/ → 重配 `-DINSIGHT_BUILD_LUA_BINDING=ON` 重建 `insight_lua` 目标后 choice 对齐恢复;④ smoke 必须 x64 LuaJIT(32 位 lua.exe 加载 x64 paddle_core.dll 报 Win32 错误),backend 依赖 fftw3/libopenblas 须 `build\backends\cpu` 在 PATH。**下一步 = 2.12 M1 验收:MNIST > 95%** |
| 2026-10-26 | **2.10 paddle.optimizer(SGD/Adam 首批)完成(蓝点 → 2.11)** —— `lua/paddle/optimizer.lua` Optimizer 基类 + SGD + Adam 全部 argrule 包装。**M1 无融合算子(10-optimizer.md §2 前提改写)**:`sgd_`/`adam_` 全是被 skip 的 in-place 变体(skip_rules.lua:45)→ **组合基础算子 + 核公式直抄**(SGD `param -= lr*grad` cpu/sgd_kernel.cc:39;Adam adam_functors.h:325-345:lr_eff 含 bias correction、mom1/mom2 递推、denom=√m2+ε·√(1-b2p);βN_pow **初始=βN**(adam.py:311-335,非 1)且每步 `*=βN` cpu/adam_kernel.cc:118-119)。**新增 C ABI 原语 `pd_tensor_copy_from`**(paddle_c.h Group 3 + tensor.cc,内部 `Tensor::copy_` tensor.h:510,深拷贝进参数本体、保持 autograd meta/leaf 身份——Python `_C_ops.sgd_/adam_` ParamOut in-place 语义)+ sol 绑定 `t:copy_from(src)`。**step 包 no_grad**(optimizer.py:2060 的 `@no_grad`,组合算子不得在 leaf 上建图,pcall 恢复)。**clear_grad 置零**(grad shell 共享 autograd 存储 autograd.cc:167,copy_from(zeros_like) 写本体,eager_method.cc:1066 set_to_zero=true 语义)。**OPTIMIZER_SMOKE PASS(18 断言)**:SGD/Adam 一步手算定值(含 β_pow 初值 0.9/0.999、第二步 bias correction 推进)、weight_decay 耦合 L2、clear_grad 后 grad=0、参数写回保身份、5 步 Linear+MSELoss+Adam loss 下降 + 8 smoke 回归全绿(NN_CONTAINERS 43/NN_LAYERS 87/NN_FUNCTIONAL 107/NN_LINEAR/NN_LAYER/OPS/AUTOGRAD/TENSOR)+ lint 全绿。**踩坑(实测 3)**:① pl.class 必须 `class()` 而非 `class("Optimizer")`(字符串名报 "must derive from a table type");② `parameters:len()` 只对 pl.List 存在,普通 Lua 数组报 nil → 谓词与镜像循环统一用 `#v`;③ smoke 第二步 backward 会累积梯度(autograd_smoke 同款语义),复算前必须先 clear_grad。**剩余(随 2.10 后续)**:Momentum/AdamW、lr 调度器、参数组、grad_clip、state_dict 接线、set_to_zero=false。**下一步 = 2.11 paddle.io(单 worker)** |
| 2026-10-26 | **2.9.5 容器完成(蓝点 → 2.10)** —— `lua/paddle/nn/containers.lua` 三个容器全继承 Layer(D27,is_a(nn.Layer) 为真,state_dict/parameters/train 递归零特例)。**构造 = argrule parse_whole_first 变长形态**(规则表仅 `{ name="self", type=argrule.table }`,回调收 whole,whole[1]=实例、whole[2..]=子层;`Sequential{ l1, l2 }` / 命名对 `Sequential{ {"fc1", l1}, ... }` / `LayerDict{ {"conv1", l1}, ... }`)。**方法层 1-based↔0-based 转换(D-R15 双基准)**:用户下标 ml[i] 1-based(按 order 书序取第 k 个,负数从尾数),state_dict 键名 0-based 字符串("0.weight")。LayerList append/insert/extend,Sequential forward 依序 + append/insert/extend,LayerDict update/keys/values/iter。**NN_CONTAINERS_SMOKE → 43 断言**(镜像 test_layerlist.py 空表 insert 边界 + test_imperative_container_layerlist.py 的 append/insert(-1)/extend/forward shape + LayerDict 行为 + state_dict 键名 + is_a + #ml==0)+ nn 全家 5 smoke 回归全绿 + ops/autograd/tensor 回归全绿 + lint 全绿。**踩坑(3 个 argrule 形态陷阱,全实测)**:① 空构造走 parse_position_table 直接收 **self 实例**(带子层才走 parse_whole_first 收 whole 表),回调须 `rawget(whole, FIELDS)` 区分;② 方法规则表第一规则不能叫 "self"(parse_self_call 对裸表第二参数做构造展开 → extend({l1,l2}) 被拆成 3 位置参数报错),改 `{ name="container", type=Layer }`;③ insert 直接操作 sublayers 槽绕过 __newindex 时,搬移新键 "n" 必须手动补进 order 书。FIELDS 键经 layer.lua:602 模块表导出,不在 Layer 类表上(须 `layer_module.FIELDS`)。**下一步 = 2.10 paddle.optimizer(SGD/Adam)** |
| 2026-10-25 | **2.6 全部验收完成(蓝点 → 2.7)** —— 2.6.2 `paddle.scope` + `core.memory_allocated`(ee03f65)+ autograd_smoke 补 stop_gradient nil-grad 断言(0e17fe7)。06-autograd.md §5 七项验收全过(MLP 手算梯度 1e-6 / grad==backward / no_grad 错误恢复 / no_grad stop_gradient / **scope 显存下降——probe 实证 memory_allocated 真实跟踪:+4000004B→0** / 累积到 8 / nil-grad)。**scope 实现**:纯 Lua 进入水位 + 退出 `collectgarbage("collect")` 施压(api/scope.md §6③),逃逸保守(返回值/upvalue 捕获天然存活)。**坑**:scope_smoke 初版断言 `after<=before` 太弱(before=after=0 也能过)→ 加 peak_inside 断言后才证明分配可见、回收生效(先验证数据源再断言)。OOM 回调随 T-M1-18(GC)。详见 tasks.md T-M1-10 |
| 2026-10-25 | **2.6.1 autograd 绑定完成(cd61d8e,T-M1-10 DONE)** —— `lua/paddle/autograd.lua`(backward/grad/no_grad/enable_grad/set_grad_enabled/is_grad_enabled)+ `tensor.lua METHODS.backward` + `csrc/capi/autograd.cc`(`pd_grad`/`pd_has_grad`/`pd_set_has_grad`,`pd_backward` 扩 grad_tensors)+ `csrc/sol/tensor_binding.cc`(core.backward/grad/has_grad/set_has_grad + usertype backward/grad/stop_gradient)。AUTOGRAD_SMOKE PASS(2 层 MLP 手算梯度 1e-6 / grad==backward / no_grad pcall 恢复 / 累积到 8)+ 旧 smoke 无回归 + lint 全绿。**核心踩坑:sol2 把 nil 中间实参当参数链终止符**(探针矩阵实证:`({1},nil,true)→c_has=0`、`({1},{},true)→c_has=1`),修法 = Lua 层调 core 中间参数永不传 nil、用 `{}` 空表/显式默认值。剩 06-autograd.md §5 验收 paddle.scope/OOM/x.grad nil 提示,随 T-M1-18 |
| 2026-10-24 | **主线① API 迁移标注核心抽查完成** —— `inventory.md` §3.1 从 14 批扩到 **34 批 / 268 行 `paddle.*` 成员**(提交 8b1ea3a→3c3b6ea),PYTHON 桶核心成员全部覆盖(创建/算子/归约/索引/逻辑/随机/激活/复数/三角/位运算/统计/linalg 子模块/全局态/工具),每个成员带上游 `file:line` + 三态去向 + C4 标注;剩余为 in-place 变体/常量,随生成器覆盖。主线②(M0 验证)此前已全部完成并开 G1(59e12ff)。**下一步待用户定:开 M1(建 csrc/ lua/ 骨架)/ 继续抽查剩余成员 / 其他** |
| 2026-10-23 | **✅ G1 闸门通过,M0 全部 17 项必做完成** —— 补完 T-M0-14/15/17/18/19 五项(#14 strided_slice=view、#15 OpProtoHolder 无 pybind 可用、#17 jit::Load 可链接可加载、#18 手工 AttributeMap 喂 run_program_ad_func、#19 SaveTensor/LoadTensor 格式稳定),前 11 项此前已 DONE。产出 `m0-report.md` §0 G1 验收总表。**当前允许 M1 全部工作**(建 `csrc/`/`lua/`、rockspec、CMakeLists)。遗留(不阻塞):Q-24(fc+oneDNN forward bug)、#20/#21(服务 M4 可跳过)。详见 `process/m0-report.md` §0 |
| 2026-10-23 | **T-M0-19 DONE:SaveTensor/LoadTensor 格式稳定性**(#19 ✅)。`tools/smoke/smoke_save_load.cc` 实测 PASS(exit 0):2x3 float32 往返无损、version=0、重存字节一致(file_size=50)。格式 = uint32 版本 + LoD + TensorDesc proto + 原始数据(`dense_tensor_serialize.cc:69-81`/`dense_tensor_tostream.cc:97-228`);Python 侧同链(D19 成立)。Lua `paddle.save/load`(单张量)直接以它为线格式。详见 `m0-report.md` §20 |
| 2026-10-23 | **T-M0-18 DONE:手工构造 AttributeMap 喂 `run_program_ad_func`**(#18 ✅)。`tools/smoke/smoke_run_program.cc` 实测 PASS(exit 0):`AttributeMap` 纯 C++ 构造(`type_defs.h:51/73`),按 `RunProgramImpl` 键全量填充(`run_program_impl.cc:449-490`),空 program 触发预期 C++ Traceback、无 pybind 泄漏。P16 静态图运行时参数可纯 C++ 构造。详见 `m0-report.md` §19 |
| 2026-10-23 | **T-M0-17 DONE:`jit::Load` 可链接可加载**(#17 ✅)。`tools/smoke/smoke_jit_load.cc` 实测:`libfluid_jit.lib` 导出符号、`.pdmodel/.pdiparams/.meta` 全读入、New 引擎启动。发现 ① 链接缺口(GetFeedTargetNames 在 pybind 目录,冒烟自带 shim);② forward 撞上游 fc+oneDNN bug(记 **Q-24**,非无 Python 特有,不阻塞)。详见 `m0-report.md` §18 |
| 2026-10-23 | **R42:生成器全 Lua 重写,开发期工具链也零 Python**(人拍板)。原 C9"生成器可用 Python"升级为硬约束:用户要求「代码生成全部用 lua 重新复刻,用户的电脑上面不装 python 也可以用 Paddle」。实测 `ops.yaml` 无锚点/多行标量/合并键 → 纯 Lua 子集解析器 `yaml_subset.lua`(~300 行)可行;Paddle 的 Python 生成器降级为行为参考与 CI 对拍。翻转落地:`AGENTS.md` C9、`03-codegen.md` §1/§2/§3.1/§6、`ci.md` §6 ③④/§7、`layout.md`、`overview.md`、`feasibility.md`、`conventions.md`、`WORKPLAN.md` 2.3.1/2.3.2。唯一保留 Python:`tests/parity/` 对拍基准(CI 校验手段,非用户工具链)。详见 `process/decisions.md` R42 |
| 2026-10-23 | **T-M0-11 DONE:纯 Lua pickle 读真实 `.pdparams`**(#11 ✅)。unpickler 实现在**独立仓库 `E:\code\lua-pickle`**(rock/模块名 `pickle`,双向可逆,依赖全可选 pcall 探测;分层:认识上游 penlight/Insight7、不认识下游 paddle)。`tools/check.lua` 在本机 Lua 5.1.5 上读通 `m0-11-sample.pdparams`(326B, protocol 4)并与 Python `pickle.load` 权威基准逐字节对拍 PASS。关键实现:68-opcode 栈机对照 CPython `Lib/pickle.py`;numpy 还原对照 numpy 2.4.6 实测(`dtype` REDUCE+BUILD 拼 `<f4`、ndarray `_reconstruct`+5 元组 BUILD);**踩坑:Lua 5.1 `#` 对洞表未定义** —— TUPLE2/3 初版 `stack[#]=nil` 收缩栈致后续 REDUCE 索引错位,改 `table.remove` 修复。CI 框架定案 **busted**(Lua 侧)+ **pytest**(开发期 Python 工具)。详见 `m0-report.md` §15,仓库 `lua-pickle/docs/design.md` |
| 2026-10-22 | **T-M0-10 DONE:堆追踪 vs Lanes 分配器实测**(#10 ✅)。`tools/smoke/lanes_alloc_check.cc` 输出 `LANES ALLOC PASS`:3 个 lane state 的 allocator 全 != counting_alloc(**LuaJIT 下 master 的自定义 allocator 到不了 lane**,`state.c:253-255`);**陷阱:`lua_setallocf` 必须链式转发原分配器,裸 realloc/free 替换 = 0xC0000374 堆损坏**(vcpkg LuaJIT 是 lua51.dll 自有 CRT 堆)。落地:堆追踪做张量字节计数器与 Lua allocator 无关(详见 `process/m0-report.md` §14)。WORKPLAN **1.5 ✅,** 🔵 移至 **1.6**(T-M0-11..19) |
| 2026-10-22 | **T-M0-09 DONE:Lua 5.4 `__close`/`__gc` 语义实测**(#9 ✅)。`tools/ci/lua_close_check.lua` 在 5.4.7 + 5.1.5 上 PASS,已登记 l0.yml lua-matrix。关键发现:**GC 只调 `__gc`,不调 `__close`** —— RAII usertype 必须双挂且幂等(详见 `process/m0-report.md` §13) |
| 2026-10-22 | **✅ G0 闸门通过** —— `WITH_PYTHON=OFF + ON_INFER=OFF`(无 Python 训练态)编译成功:5195 files / 9.90 GB(`build-nopy`,Ninja Release,`-DWITH_SHARED_IR=OFF`,`-j6`),5 个验收符号全部确认导出;`tools/smoke/smoke.exe` 冒烟输出 `SMOKE PASS: a.grad == 4.0, b.grad == 3.0, max_err=0`(T-M0-01/T-M0-02 DONE)。Paddle 补丁 **0001**(`legacy_eager_codegen` no-op target)应用且与 `patches/paddle/` 逐字节一致(C2 满足)。记录 `process/m0-report.md` |
| 2026-10-21 | 根目录作业手册 `CLAUDE.md` 更名 `AGENTS.md`(`git mv`,历史保留),全仓库 16 个文件 43 处引用同步替换,无残留 |
| 2026-08-03 | 建立 `AGENTS.md` / `process/status.md` / `process/tasks.md` / `process/conventions.md` / `process/decisions.md` / `process/open-questions.md` / `README.md` |
| 2026-08-03 | `research/reuse.md`:执行器复用调研,推翻"自研静态图=独立项目"的评估 |
| 2026-08-03 | `research/to-static.md`:AST 选型 luacheck parser;源码契约可验证化 |
| 2026-08-03 | `plan/overview.md`:索引改全 1-based;排除清单 9→5 项;Ocean/Metrics 移至 M3 |
| 2026-08-03 | 目录重构:全部文档收进 `docs/migration/{plan,process,research}/`;`docs/` 下只留这一个子目录,未来的 API 说明另开目录 |
| 2026-08-03 | 建立根目录三语 README(英文默认 + zh-CN + zh-TW)与 `LICENSE`(Apache 2.0) |
| 2026-08-03 | `plan/roadmap.md`:新增总计划,P0–P18 依赖图 + 每阶段开工条件与完工判据 |
| 2026-08-03 | `plan/modules/`:新增 19 份模块详细设计(约 2700 行);`plan.md` 更名 `overview.md` |
| 2026-08-03 | `09-nn.md`:恢复**自动注册**(R17);`13-lanes.md`:Tensor 跨 lane 改用 `__lanesclone`,放弃 deep userdata(R18);Q-11 关闭 |
| 2026-08-03 | **新增 `plan/api/`(按 Lua 模块的接口设计)** —— 与 `plan/modules/`(按阶段的实现设计)分离:一个是「造出来长什么样」,一个是「怎么造」。立了跨模块硬规则(命名映射、index 语义必须逐模块标注、返回 `pl.List` vs 裸表的边界、`require "paddle"` 惰性加载)与固定骨架;`api/io.md` 作为样板写完。工程树里每个模块新增 `x.y.0 API 设计` 子节点 —— **先接口后实现** |
| 2026-08-03 | **新增 `WORKPLAN.md`(总工程树)** —— 智能体按它 DFS 遍历,遍历完 = 工程完成;新增 `plan/layout.md`(权威目录树 + 文件级落地顺序 + 生成代码进版本库的决策)与 `plan/ci.md`(四层 CI、阶段解锁表、五条机器红线)。关键设计:**兄弟节点排成拓扑序**,使朴素 DFS 自动满足 DAG 依赖,`前置` 字段退化为断言 |
| 2026-08-03 | 人的三条决定落盘:**① `nn.LayerList` 改为继承 `Layer`**(R22,Layer 优先;连带发现 5.1 的 `ipairs` 用 `lua_rawgeti`,`ipairs(ml)` 会静默跑空 -> 改用 `ml:iter()`,新增 Q-16);**② 「不引入新的强制 C 依赖」禁令取消**(R23,判据改为边际成本,`AGENTS.md` §9.1;解禁 HTTP 下载与图像解码,Q-08 风险下降);**③ Insight7 的 `axis` 按 bug 修成 1-based**(R24,成员索引与维度索引都要 1-based,顺手做、P12 前完成;待拍板 P1 关闭、Q-12 转已决)。新增 D27–D29 |
| 2026-08-03 | **新增 `plan/foundations.md`(生态基座)**:Penlight 定为一等公民(R19/R21),Insight7 顶替 numpy 的位置(R20)。新增硬约束 C11、决策 D23–D26、未解问题 Q-12–Q-15;`conventions.md` 章节重编号(§2 生态基座、§3 与 Python 的已知差异) |
| 2026-08-03 | **argcheck 评估落盘,当天翻案两次(R25 -> R26)** —— ① 先推翻人的两个前提:「硬编码 Torch7」不成立(耦合共 32 行 2 处,`env.istype` 原注释就是 `-- user configurable function`);「过时」也不准,真实病灶是 `graph.lua:13` 拿 `tostring(t):match(0x…)` 当标识符,**MSVC 的 `%p` 不带 `0x` -> 带默认值的规则集在 Windows 上必崩**(改 2 行后上游全套测试通过)。② 据性能(2597 ns/call)给出「冷路径 vendored argcheck」= **R25,当天即被自己推翻**。③ 补测「能不能表达」:argcheck 对每条规则枚举三态共 **3^N** 路径,9 个可选参数 1.37 MB / 840 ms,**10 个就 `control structure too long`** —— 而 `Conv2D` 11 个、`Adam` 12 个、`DataLoader` 16 个(3^16,**挂死**),**R25 说的「冷路径」正好就是这张表**。④ 定案 **R26:不 vendor,取 schema + `usage.lua`,自写 ~150 行 O(N) 生成器 `_args.lua`** —— 原型实测 3 参 403 ns(快 6.4 倍)、17 参 3.6 KB / <1 ms。教训写进 `decisions.md` §2.11:**找到第一个可接受的缺点会让人停止寻找第二个;「多慢」是程度问题,「能不能表达」是有无问题,应该先问有无** |
| 2026-08-03 | **参数解析器独立成项目(R27/D31),并按人的两条追加约束定型** —— ① **不轻易造轮子**:普查了 luarocks 全部候选(`tableshape` / `typecheck` / `checks` / `ltypekit` / `geoffleyland/argcheck`),**没有一个提供「同一份签名同时吃位置调用与具名表调用 + 默认值 + usage」** —— 因为那是 **Python kwargs 的形状**,而 Lua 自己没有 kwargs。所以只自写「调用约定层」(~200 行),**类型判定层借现成的**:`type` 槽定为可调用契约,`tableshape` 的类型对象本身就是 callable,塞进去就能用(R28/D32)。② **50 个参数**不是假想需求:Paddle 真实最大签名 `ResNetBasicBlock.__init__` **43 参数 / 33 可选**(`resnet_block.py:434`),≥12 参数的有 156 个。实测 Lua 5.1 三道墙 = **60 upvalue / 200 局部变量 / N=122 寄存器**,而 argcheck 是**一规则若干 upvalue** -> 43 参数 ≈ 86 个 upvalue,**即使没有 3^N 也编不出 Paddle 最大的签名**(R29/D33)。改成单表 upvalue 后实测 50 参数 7.4 KB / ~1 ms / 3.75 µs,N>100 走表形态(1000 参数仍可编译)。③ 名字不能叫 `argcheck`(已被 `geoffleyland/argcheck` 占用),建议 `argsig`(待拍板 P10);④ 「基于 Penlight」与 §1.3 的 vendor 决定冲突(Penlight rockspec 依赖 `lfs`),**新增待拍板 P9**,拍板前按「两边都改声明依赖」写。CI 红线 ①b 从 2 条扩到 4 条,新增 43 参数基准 |
| 2026-08-03 | **人拍板 P9:Penlight 不再 vendor,改为全生态地基级 rock 依赖(R30/D34)** —— 原话「pl 为默认依赖项,pl 在咱们所有的项目里面为地基级别的东西」。vendor 的四条理由里第 1 条(避 `lfs`)在 R23 已作废、第 3/4 条是便利性,只剩版本锁定,而它靠 rockspec 锁 minor + CI 语义测试就能达成。决定性的是 vendor 自带的代价:**两份 `pl.class` 的实例互不 `is_a`** —— 生态里有 paddle-lua / Insight7 / `argrule` / metrics / ocean 五个消费者,这个坑会在每两个库之间各出现一次。连带:`_vendor/pl/`(5374 行)从 `layout.md` / `04-packaging.md` / `overview.md` 删除;`luafilesystem` 进入传递依赖(但我们自己不 `require "lfs"`);待拍板 P7 改写为「rock 版本区间怎么定」;CI 新增红线 `grep -rn "_vendor/pl" -> 失败`。同时新增 `plan/argrule.md`(176 行)——「新时代 argcheck」的孵化说明书,对着 argcheck 列出继承/丢弃/新增三列账,每行带上游 `file:line` |
| 2026-08-03 | **签名层的用户端表面定型(`plan/argrule.md` §2 §2.5,384 行)** —— 人给的形状:`local rule = require "argrule.rule"`;规则里 `name`/`type` 可位置写(`{"x","Tensor"}`),**规则表自己也遵守它自己的调用约定**;`help` 砍掉只留 `doc`(argcheck 两个都有还要 assert 二选一,`init.lua:80`);装饰器直接吃 `_C_ops.softmax`,不包 lambda。落地时补了四条:① **位置槽只到 2**(第三个位置是 `default` 还是 `doc` 说不清);② 类型短名 `"Tensor"` 走 `alias`,**全名是规范,短名重复注册直接报错**(一个进程里 paddle 和 Insight7 同时在);③ 公开 API 一律全具名(要拿来生成文档,且会被当范例抄)—— 写进 conventions,不进 CI;④ ★ **`paddle.zeros{2,3}` 的真歧义**:第一个参数就是 table 时,表形式调用无法与「一个 table 实参」区分,**必须显式 `nonamed = true`**(逃生舱从 argcheck 继承,`init.lua:53-57`),判据机械可查已进 CI 红线 ①b —— 不用启发式,因为猜错的那次是静默的错误结果 |
| 2026-08-03 | **新增跨模块硬规则「枚举参数一律不接受裸数字」(`api/README.md` §2.1.1)** —— 人的原话:「dtype 必须是 paddle.dtype 类型或者是 string,数字不应该代表类型」。三条理由里第二条是意外收获:**它把 `paddle.zeros{2,3}` 的调用歧义消掉了** —— `{2,3}` 当「表内位置」解释时 `dtype = 3` 过不了类型检查,于是确定性地落到「整个表是第一个实参」,**不需要写 `nonamed`**。因此 `argrule.md` §2.6 从「必须写 `nonamed`」改成**四步定死的解析顺序**,只有「表内位置」与「整表实参」两种解释**同时**成立时(如 `full{{2,3},1.0}`)才要求显式声明。两条规则相互依赖,**要改一起改**。同时定下短名原则:**类型短名 = 用户能 `local Tensor = paddle.Tensor` 拿到的那个导出名**(对应 Python 的 `from paddle import Tensor`),`Tensor`/`Place`/`DType` 归 paddle、`Array` 归 Insight7,短名重复注册直接报错。CI 红线 ①b 增至 6 条 |
| 2026-08-03 | **消歧判据补上「必填参数」这一半,并新增 `extend` 处理共有类型** —— ① 人指出 `full{{2,3},1.0}` 其实不歧义:`fill_value` 必填无默认,所以「整表当 shape」这条路本身走不通。判据因此从「类型全过」改成**「类型全过 **且** 必填参数都有值」** —— 少了后半句会凭空造出一堆假歧义。真歧义的条件变得很苛刻:规则 #1 接受 table **且其余参数全可选**,典型是 `concat` / `stack` / `meshgrid` 这批**第一个参数是列表**的函数,它们一律写 `nonamed = true`(写了之后 `concat{a,b}` 反而天经地义)。② 人指出 **Insight7 也有 `Place` / `DType`** —— 因为 Insight7 的 API 本来就照着 Paddle 设计。所以这不是撞名是同一概念:新增 `argrule.extend(name, pred)`(谓词取或),`register` 撞名仍报错,两者区分开。顺带记一笔长期方向:`DType`/`Place` 最好在 C 层就是同一个值类型,零拷贝互操作已要求布局对齐,dtype 却还要在边界转换一次 |
| 2026-08-03 | **`shape` 一类参数改用 `IntList`,且判据是「是个容器 + 装的是整数」而不是类名单(R31)** —— 人的原话:「paddle 里面 shape 必须是 tuple or list or np.ndarray 不能是数字」「**反正需要是个容器**」「**而且装的是整数**」。我先写成 `{"table","pl.List","insight.Array"}`,**当天即被自己推翻**:那是把「容器」硬编码成框架名单,用户自己的容器类会被无理由挡住,正是 §4 零框架硬编码要挡的。改为组合子 `argrule.list_of(elem)`(探容器协议 + 逐元素套 `elem`),`IntList` / `TensorList` 只是宿主注册的别名。容器协议:长度 `#o` -> `:len()` -> `:size()`(⚠️ **5.1 的 `__len` 对 table 无效**,进 M0 #24 实测)、取元素 `o[i]` 1-based、自报 dtype 走 O(1) 快路否则逐元素 O(n)。**意外收获:元素逐个查把 `concat` 的歧义也消掉了** —— `concat{a,b}` 的②里 `x=a` 是 Tensor 不是 TensorList、`concat{{a,b},2}` 的③里元素 `2` 不是 Tensor,各自出局。**所以上一版「第一个参数是列表的函数必须写 `nonamed`」作废**,真歧义要求 `list_of(E)` 且 `E` 自己接受容器,现有 API 里一个都没有。教训与「必填参数是天然消歧器」同源:**判据越弱,假歧义越多** |
| 2026-08-03 | **`Tensor` 也满足容器协议(人的决定),并纠正我自己的两处断言** —— 人:「Tensor 也应该满足容器协议,毕竟只要是个 int 容器按说都应该行」。① 上游核实通过:`ShapeLike = Sequence[int|Tensor|None] | Tensor`(`_typing/shape.py:22-33`),"若 shape 是 Tensor,须是一维"(`creation.py:1832`),**且 list 的元素可以是 0-D Tensor**(`:1831`)。② 因此容器协议分 **plain / opaque** 两级 —— 区别不是"谁写的",是**逐元素访问贵不贵**:对 GPU 上的 Tensor 逐元素查类型 = n 次设备同步,**红线,禁止**。选路机械:`E` 是标量类型就用容器自报的 dtype+ndim 做 O(1) 证明,否则逐元素;没有 O(1) 证明又不许逐元素 -> 判否。**这条判据自己算出了上游的行为:一维 int Tensor 是合法 `shape`(收),二维 Tensor 不是 `TensorList`(`concat` 的 `x` 是 `Sequence[Tensor]`,`manipulation.py:1482,1507`,不收)—— 没写任何特例。** ③ ⚠️ **纠正**:我昨天写的「`paddle.zeros(5)` 本来就是错的」在当前 develop 上**不成立** —— 上游有 `@size_args_decorator`(`decorator_utils.py:406-437`),`ones(1,2,3)` / `ones(5)` / `ones(size=[...])` 全合法。但注意上游的做法:**没有把 `int` 加进 `ShapeLike`,而是用装饰器在签名外面归一化**。我们照抄这个分层 —— 表级选项 `sizeargs = "shape"`,`type` 仍是 `IntList`(`argrule.md` §2.4)。连带:第一个位置实参是整数时全部位置实参归 `shape`、`dtype` 只能具名(上游同此) |
| 2026-08-03 | **P10 拍板:签名层定名 `argrule`** —— `plan/argsig.md` -> `plan/argrule.md`,全仓库引用、rockspec 依赖项、WORKPLAN 节点 1.7.0 同步改名;`foundations.md` §5.4.7 与 `decisions.md` P10 记下"我建议的是 `argsig`,人选了 `argrule`"。**剩下的动作:去 luarocks 占位** |
| 2026-08-03 | **`sizeargs` 降级出签名层,`IntList` 的元素检查下放转换层(R32)** —— 人的两问:「`sizeargs` 之前有讨论过吗」**没有,是我上一轮临时加的**;「我想的是在函数里面有个 if 判断如果有小数直接 error」**对,而且比放类型层更好**。① `sizeargs` 全 Paddle 只用在 5 个函数(`ones`/`zeros`/`empty`/`randn`/`rand`,`creation.py:1644,1807,3081`、`random.py:961,2343`),而上游自己就是**装饰器在签名外面** —— 照抄分层比照抄行为更重要,做成 paddle-lua 侧 ~10 行,签名层零改动。② 元素检查下放的判据是机械的:**去掉它之后调用仍唯一解释 -> 可下放**。`IntList` 满足 -> 转换层 `if` + `error`(那步反正要遍历 n 次,类型层再扫一遍是查两遍;0-D Tensor 元素也只有那层处理得了;报错还能带下标 `shape[3] must be an integer, got 2.5`);`TensorList` 不满足(`concat{{a,b},2}` 靠元素类型出局)-> 留类型层。**红线:必须 error 不许静默取整、必须指向调用点、C++ 异常不得穿过 Lua(C7)** |
| 2026-08-03 | **`sizeargs` 整个砍掉,并升成一条通则:上游的兼容糖一律不移植(R33)** —— 人:「用得少的东西,为了 API 简洁似乎就该去掉」。决定性的不是"用得少",是**上游加糖的原因在 Lua 侧不存在**:Python 的 `zeros([2,3])` 又是括号又是方括号才需要 `zeros(2,3)`;Lua 的表调用本来就省括号,**`zeros{2,3}` 一样短** —— 收益 0,成本照付。同一条理由挡住整层兼容装饰器:**291 处参数别名**(`concat(tensors=,dim=)`)、5 处变长 size、`reshape(2,3)` 等。别名还额外带两个坑:`concat{x=a, tensors=b}` 要复制 291 次「不能同时给」的检查(上游 `decorator_utils.py:181-184` 抛 ValueError);`dim`/`axis` 两个名字 = index 语义标注表两条记录,漏标一条就是静默 off-by-one。**代替方案:教学式报错 `did you mean: paddle.zeros{2, 3}`**,只在错误路径上,零运行时成本。新增 `api/README.md` §2.1.3,例外判据「这个写法在 Lua 里比规范写法更短或更清楚吗」,**理由不能是"上游有"** |
| 2026-08-03 | **`decorator_utils.py` 整层不移植(R34/D35)** —— 人的原话:「这东西就是 Paddle 为了 PyTorch 用户用得惯才搞的,lua 里面不用考虑这些,**我们 Paddle 框架就应该用自己的语法和规范**」。范围从「逐个判断哪些糖要移植」升成「整层跳过」:1451 行 / 30+ 装饰器 / 68 个模块 import 它,全文 **51 处** `PyTorch`/`torch.`(docstring 直写 `PyTorch: torch.block_diag(x,y,z)` / `Paddle: paddle.block_diag([x,y,z])`,`:923-940`),甚至有专门劝返 torch 关键字的 `forbid_keywords`(`:517-542`)。**关键证据:35 处 `wrapper.__signature__ = inspect.signature(func)`** —— 上游自己把规范签名保留在内层,**所以我们的生成器读到的本来就是规范签名,忽略这层是默认行为而不是额外工作量**。⚠️ 唯一要逐个确认的:少数装饰器可能不只改参数(`legacy_reduction_decorator` / `view_decorator`),判据「壳只动参数、内层签名不变」,发现改了行为的记 OPEN_QUESTION |
| 2026-08-03 | **新增硬约束 C12:用户可见的 API 一律用 Paddle 自己的规范,不引入 PyTorch 的命名与惯例(R35/D35)** —— 人:「所以我们的 paddle-lua 也不要那些 PyTorch 的东西」。**光跳过 `decorator_utils.py` 挡不住** —— 一批 torch 风格参数**已经进了上游的规范签名本身**:`zeros(shape, dtype, name, *, out, device, requires_grad, pin_memory)`(`creation.py:1807`),而 Paddle 自己的名字在 `to_tensor` 里原样留着(`place` / `stop_gradient`,`:1124-1129`)。取 Paddle 那套:`stop_gradient` / `place` / `axis` / `x` / `shape` / `place=CUDAPinnedPlace()`。**`requires_grad` 必须挡住的真正理由:它与 `stop_gradient` 取反、默认值也反**(`False` vs `True`)—— 两个名字并存时搞混一次就是**静默地训不动**,没有报错只有 loss 不降。⚠️ 例外:`Tensor.size`(元素总数)是 Paddle 原生属性,不在禁用之列。**边界写死:约束用户看得见的表面,实现层不受限**(GC 抄 Torch7 九层 D5、schema 抄 argcheck D30 照做,因为用户不会写到它们)。CI 判据 `grep -rnE 'name *= *"(requires_grad|device|dim|input|tensors|pin_memory)"' lua/`。新增 Q-19(`out=` 是能力不是命名,倾向 v1 不做)、Q-20(`decorator_utils.py` 里是否有"壳改了语义"的例外,P3 前查完)|
| 2026-08-03 | **「尾随选项表」这个写法不存在,一张表就是全部参数(R36)** —— 人指着 README 首屏说:「DataLoader 不应有额外的 `{}` 进行包装」「**你还不如直接 `{ds, batch_size=...}`**」。查下来**不是风格问题,那一行按我们自己的规则直接报错**:`DataLoader(ds, {batch_size=64})` 是两个实参的**位置调用**,规则 #2 `batch_size:number` 收到了一张 table。修法不是逐处订正,是把**混合表**写进 `argrule` 解析顺序的第 ① 步 —— 一张表里数组部分按位置填前 k 条规则、具名键按名字填、同一参数给两次即 `error`,语义与 Python「位置在前、关键字在后」一致。于是每个 API 只有三种合法写法(位置 / 全具名 / 混合表),**没有第四种**。⚠️ **教训:`f(x, {…})` 与 `f{x, …}` 只差一个字符,而前者是绝大多数 Lua 库的习惯** —— 我自己写的 README 错了,还反复读过多次都没发现,人一眼看出来。这类「读着完全正常、却跑不通」的错误只能靠机器:CI 红线 ①b 新增 `args_no_opts_table.lua`,**且必须扫 `docs/`**(文档是用户抄走的第一份代码)。连带订正 3 份 README + `overview.md`(4)+ `03-codegen.md` + `11-io.md`(2)+ `roadmap.md` + `07-serialization.md` + `research/reuse.md`;新增 `api/README.md` §2.1.5 |
| 2026-08-03 | **一次自由讨论的落盘:新增 `research/ecosystem.md`(生态构想与顺序)** —— 内容不是承诺,是"为什么这么排序"。① 反复验证出一条判据:**「语言无关」= C ABI + 一份内存描述协议**,在 PIL(重活本来就在 libjpeg/FreeType,迁移=写绑定)、numpy(护城河是 buffer protocol/DLPack 不是 API)、设想中的 InsightPlot(资产是中间那层 display list)上都成立 —— 与 `argrule` 的「容器是协议不是类名单」(R31)是同一条教训。② **R38:索引基准与内存序属于绑定层**,Insight7 已是 `src/` + `bindings/{python,julia,lua}` 架构,Python 0-based / Lua 1-based / Julia 1-based+column-major,**同一个核心** —— Julia 那列是决定性证据(连内存序都得在绑定层处理)。这让 R24 从"针对 Lua 的修补"升为通则,我们依赖的 1-based 不会被回退。③ 实测 `python/paddle` 全部 `.py` 只用到 **132 个 `np.*` 符号**(numpy 公开 API 约 600),前 34 名一半是 dtype 与常量,**真正的函数只有十五个** —— 所以"先做 numpy 功能"的判据应改为"paddle-lua 用得到的子集",且三步不该串行。④ 新增 **Q-22**(phi 层的 DLPack 通道,决定 Insight7 协议)、**Q-23**(Array API Standard 是否如我记忆所述 —— **整段凭记忆,未核实**)、待拍板 **P11**(上游若把 `axis` 改名 `dim` 跟不跟,建议不跟)。⑤ `ci.md` 新增 §7.1:**数值对拍测不出「视图 vs 拷贝」** —— 两边输出值完全一样,差别只在改了返回值后原张量变没变,必须专门设计别名测试;它与 `requires_grad`/`stop_gradient` 同性质:**不报错,只是结果错**。⑥ 记下两条方法论:**没有 KPI 的红利是"能推翻自己"而不是"能做更全"**(numpy 的包袱正是来自它推翻不了自己);**Agent 最擅长帮人做的事恰恰是扩大范围**,而 60% 的框架等于 0 |
