# M3-REPORT.md · M3 完整(P15–P17)收尾报告

> 结论先行:**M3 收尾(2026-11-28)。**
> 4.1 静态图 trace、4.2 cpp_extension(本机范围)、4.4 metrics-lua / ocean-lua **全部 ✅**;
> **4.3 distributed ⛔ 阻塞**(无多卡环境,写得了测不了,待用户拍板 P2)。
> M4(script 模式 / AST)是否开工,**待用户拍板**(见 §4)。
> 本报告只列结论与出处,论证在各方模块文档与 `tasks.md` 原记录里,不重复。

---

## 0. M3 验收总表(4 个子节点)

| # | 子节点 | 状态 | 证据 |
|---|---|---|---|
| 4.1 | 静态图 trace(P15) | ✅ 2026-11-02 | `tasks.md` T-M3-01:`resnet18_trace_smoke.lua` 5 断言,`traced(x)==eager(x)` **逐位一致**,trace 0.041s;Python `paddle.jit.load` 读回 max\|diff\|=**3.8e-6 ≤ 1e-5**;3 根因修复(feed UAF / `value_of` 以 impl 指针为 key / `batch_norm_` 录制) |
| 4.2 | cpp_extension / custom op(P16) | ✅ 2026-11-02(11-28 补齐 CUDA + double grad) | `tasks.md` T-M3-02:执行链(`pd_custom_op_run`,8ca2681)/ `load{}` Lua face(ca6f3ff)/ 签名查询(5942b99)/ **EAGER 反向**(官方 `custom_linear` 的 `PD_BUILD_GRAD_OP` 零改动,`smoke_custom_backward` 11 断言 gX/gW/gB 与手算一致)/ 缓存失效 + ABI 守卫(`smoke_cpp_extension` 18 断言)。**2026-11-28 增补**:CUDA 版(官方 `.cc`+`.cu` 零改动经 nvcc 编译,GPU 前向+反向,`custom_gpu_smoke` PASS,提交 5abcbb2)+ double grad(官方 custom_tanh 两阶求导 −2y(1−y²) 与手算一致,`custom_double_grad_smoke` PASS)。余 Linux(无环境) |
| 4.3 | distributed | ⛔ 阻塞 | 无多卡环境。overview §2.1.4 / AGENTS §9:**没有多卡测试环境前一行都不写**;开工前先解决环境(单机多进程模拟或 CI 租 2 卡) |
| 4.4 | metrics-lua / ocean-lua | ✅ 2026-11-02(11-28 复核) | `tasks.md` T-M3-03:metrics-lua **19/20 指标**(仅 SSIM 结转,需 `nn.functional.conv2d`)+ `METRICS_SMOKE` **40 断言**;ocean-lua **双模式全实证**(Lightning:MNIST 2 epoch acc **0.9810** > 0.95;Keras:`prepare`+`fit{loader,epochs,val_loader}` 全链路,`OCEAN_SMOKE` 26 + `ocean_keras_smoke` 6 断言)。两仓库只调 paddle-lua 公开 API |

---

## 1. M3 窗口内的连带成果(不属 P15–P17,但同窗口完成)

| 成果 | 证据 |
|---|---|
| **GPU 线全通(2026-11-26..11-28)** | CUDA 12.9 版编译(WITH_SHARED_IR=OFF 关键项)→ 绑定 → `cuda_smoke`;CUDA 探测修复(`pd_device_count` 符号名 + device.cc 分支,e5e8b48);creation 全族 17 API 落默认设备/源 place(`top_ops_smoke` 56 断言);GPU MNIST LeNet **acc 0.9853 > 0.95**(d221537,cuDNN 9.28→9.8 换 DLL 解 sm_61);**GPU CIFAR-10 ResNet18 10-epoch acc 0.7845 > 0.78**(084be8b,~75 分钟 vs CPU 3.7h);norm/PReLU/dropout 的 place 修复(57d6e7e) |
| **顶层算子契约层** `lua/paddle/top_ops.lua` | 为首个外部消费者(metrics-lua)而建:64 个成员(dtype 字符串→枚举、IntArray 标量→表、1-based 轴);56 断言 |
| **文档站** `docs/web/` | 174 个可运行示例、API 覆盖 100%(`T-DOC-02`);站内死链 CI(`tools/ci/check_site_links.lua`) |
| **Python repr 对齐** | `tostring(x)` 按上游 `__repr__` 格式(bd9dadf)+ number 操作数按另一侧 shape/dtype 提升 |
| **三仓库切分落地(D11)** | `metrics-lua`(20 指标)+ `ocean-lua`(双模式骨架),均独立仓库、只调公开 API |

---

## 2. 结转清单(不阻塞 M3 收尾)

| 项 | 状态 | 处置 |
|---|---|---|
| 4.3 distributed | ⛔ 环境 | 待用户拍板 P2;拍板前不写(AGENTS §9) |
| cpp_extension CUDA 反向 / double grad | ✅ 2026-11-28 | CUDA 反向(custom_gpu_smoke,5abcbb2)+ double grad(custom_double_grad_smoke)均 PASS;**Linux 仍无环境** |
| metrics SSIM | 结转 | 需 Gaussian 卷积核,公开 API 无 `conv2d`;先补 `nn.functional.conv2d` 再做 |
| P15-B trace 训练态 | 可选 | 判后续可选(15-to-static.md) |
| `paddle.hub` / `distributed` 上层 | M3+ | overview §2.1.5 |

---

## 3. 数字核对(本报告引用的实测读数)

| 读法 | 值 | 出处 |
|---|---|---|
| GPU MNIST(LeNet,2 epoch) | **0.9853**(9853/10000) | 2026-11-28 实跑,d221537 |
| CPU MNIST 同批回归 | **0.9858** | 同日 CPU 回归(`run_cpu_regression_full.bat`) |
| GPU CIFAR-10(ResNet18,10 epoch) | **0.7845**(7845/10000) | 2026-11-28 实跑,判据 > 0.78 |
| CIFAR P13 吞吐 | nw=0 **3.8** / nw=4 **14.1** batches/s = **3.7x** > 3x(legacy 测法);**公平负载(两侧同增强,CIFAR_TP_FAIR=1)= 2.2–2.6 / 4.9–5.3 = ≈2.0–2.2x** | 同日 TP_ONLY 回归(OMP=1)+ 11-28 fair 复测两次 |
| vision_transforms_smoke | **46 断言** PASS | 同日回归 |
| metrics / ocean | **40 / 26+6 断言** | T-M3-03 |

---

## 4. 待用户决策

1. **M4 开工?**(5.1 script 模式 / AST,前置 D20/R40:SOT/静态图编译/script 曾被判"生态有需求再做";vendored luacheck parser 已定 D21)
2. **P2 distributed 开工?**(先解决多卡测试环境;否则整块停留 ⛔)
3. 或继续 GPU / 生态线:文档站长尾(部署验收 + 视觉细节)、Insight7 侧健壮性(`_find_and_load_backends` 依赖 PATH,建议改为相对 `_insight.dll` 定位 —— 跨仓,需授权)

> WORKPLAN 节点 4 保持 🔵 直到用户选定下一步(M4 或 P2);4.3 的 ⛔ 不因 M3 收尾而解除。
