# DECISIONS.md · 决策记录与翻案记录

> `AGENTS.md` §2 是决策**索引**;本文件是决策的**理由与翻案痕迹**。
> **翻案不是失败,不留翻案痕迹才是。**

---

## 1. 翻案记录(重要:先看这个)

已经被推翻的结论列在这里。**看到旧文档里的旧结论时,先查本节。**

| # | 原结论 | 现结论 | 推翻理由 | 出处 |
|---|---|---|---|---|
| R1 | LuaJIT 走 FFI,普通 Lua 走 sol2 | **全部走 sol2** | 绑定开销 50-200ns,比 kernel 1-10µs 低 1-2 个数量级,不值得维护两套 | `research/architecture.md` §B |
| R2 | 建议向 Paddle 上游 PR 一个 C++ DLPack 导出 | **撤回**,零上游改动可行 | `tensor.h` 的公开 API 足够在我们仓库里实现 | `research/architecture.md` §A |
| R3 | Torch7 堆追踪是可选、默认关 | **默认开** | `torch7/init.lua:189` `torch.setheaptracking(true)` | `research/gc.md` §6.3 |
| R4 | 不要用 lua_lanes/effil,自建线程池 | **用 Lanes** | Lanes 的 deep userdata 正是为我们这种场景设计的 | `research/dataloader.md` §9 |
| R5 | Lanes 做成可选依赖 | **强制依赖** | 单一 Tensor 表示、单一代码路径、少一个验证项 | `research/dataloader.md` §9.5(a) |
| R6 | 索引 1-based + `axis` 0-based | **统统 1-based** | 混合方案的认知负担是持续的;Torch7 先例;边界在库里不在用户代码里 | `plan/overview.md` §6.1.1 |
| R7 | 切片写法 `x:slice{{1,3},{}}` | **字符串索引 `x["1:3, :"]`** | Insight7 已有跨语言实现;语法零学习成本;绕开 Lua 的 `__index` 单参数限制 | `plan/overview.md` §6.1.2 |
| R8 | 关键字参数用"位置 + 末位 table" | **`_wrap` 三模式** | Insight7 `_wrap.lua` 更接近 kwargs 体验,且是纯 5.1 | `plan/overview.md` §6.1.2 |
| R9 | `dataset`/`hub`/`cpp_extension`/`jit`/`distributed` **排除** | **改判"延后"** | 把"难"和"该不该做"混为一谈了。难度决定排期,不决定范围 | `plan/overview.md` §2.2 |
| R10 | `cpp_extension` 可以直接抄 | **只有 1/3 能抄** | `cpp_extension.py` 那 1400 行本身就是一个 setuptools 插件,整块作废 | `plan/overview.md` §2.1.2 |
| R11 | 自研静态图 = 独立项目体量 | **只需 tracer + 组装 `pir::Program`** | `InterpreterCore` 提供 IR/调度/GC/pass/序列化 | `research/reuse.md` §2.1 |
| R12 | 静态图要自己建反向图 | **`run_program_ad_func` 免费提供** | 它是 `_ad_func`,自动挂 GradNode | `research/reuse.md` §4 |
| R13 | Lua 没有 AST 库,要自己写 parser | **luacheck 的 parser 覆盖 5.1-5.4+LJ 且自身跑在 5.1** | 已联网核对 README 与文件结构 | `research/to-static.md` §5 |
| R14 | `paddle.save/load` 阻塞于 pickle 解析器 | **原生 `SaveTensor`/`LoadTensor` 先行** | pickle 解决的是「读 Python 存的」;「Lua 存 Lua 读」不需要它 | `research/reuse.md` §5.1 |
| R15 | 统统 1-based,无例外 | **`state_dict` 键名里的容器下标破例为 0-based** | 键名必须与 Python 逐字符一致,否则权重互不可读,摧毁"Python 训练 / Lua 推理"的全部价值。破例范围严格限于**序列化键名字符串**,`seq[1]` 访问仍是 1-based | `plan/modules/09-nn.md` §3.5 |
| R16 | `nn.Layer` 照抄 Python 的 `__setattr__` 自动注册 | ~~改为显式 `add_sublayer` / `add_parameter`~~ **本条已被 R17 再次推翻** | (当时的理由)Lua 的 `__newindex` 只在键**不存在**时触发,重复赋值会静默漏注册 | `plan/modules/09-nn.md` §3.2 |
| R17 | (R16 的结论)显式 `add_sublayer` / `add_parameter` | **恢复自动注册** | R16 的推理**只在朴素实现下成立**。把实例的 raw 表保持为空(只放一个用户拼不出来的私有键 `FIELDS`),`__newindex` 就会在**每一次**赋值时触发 —— Python 的 `nn.Module.__setattr__` 做的是同一件事(把 param 从 `__dict__` 移进 `_parameters`)。放弃自动注册会实打实抬高用户门槛,而代价只是每次字段访问多 ~60ns(kernel 是 µs 级) | `plan/modules/09-nn.md` §3.2 |
| R18 | Tensor 必须做成 Lanes deep userdata(`DeepPrelude` / `DeepFactory`),绑定层要为此重新设计 | **sol2 usertype + `__lanesclone`** | deep userdata 的存在意义是给共享 C 对象一个原子引用计数,而 `paddle::Tensor` **本来就有** —— `tensor.h:142` 收的是 `std::shared_ptr<phi::TensorBase>`,`shared_ptr` 的计数是原子的。每个 lane 各拿一个 sol2 外壳,底下缓冲共享,零拷贝。绑定层不必为 Lanes 改任何设计 | `plan/modules/13-lanes.md` §4.1 |
| R19 | `nn.Layer` 自写 ~80 行最小类系统,明确否决第三方 OOP 库 | **用 `pl.class`(Penlight)** | 「引入依赖」的顾虑不成立:我们本来就需要 list、5.1–5.4 兼容层、安全 table 读取,自写只是把「一个依赖」换成「一个依赖 + 三个自造轮子」。「用户可能已有自己的 OOP 库」**恰恰是选 Penlight 的理由** —— 它是 Lua 生态的通用库。已核实 `pl/class.lua` 的 `_create` / `_class_init` 两个官方钩子刚好能承载自动注册,与 R17 不冲突 | `plan/foundations.md` §1 |
| R20 | Insight7 只是「字符串索引 / `_wrap` 三模式的参考实现」 | **Insight7 顶替 numpy 的位置,一等公民** | 它的 Lua 绑定的 dtype 常量与 Place 构造器**本来就是 Paddle 命名**(`bindings/lua/insight/init.lua` 头部注释写着 "Paddle-style"),切片语法与 `_wrap` 我们已经在抄它。选它不是「引入一个数组库」,是「把已经对齐的那半边接上」 | `plan/foundations.md` §3 |
| R22 | `nn.LayerList` 继承 `pl.List`,`Layer` 能力靠父层特例展开 | **继承 `Layer`,Layer 优先** | (人的决定)`is_a(nn.Layer)` 为假是**语义错误**,不是可接受的差异:`LayerList` 装的是层、参与前向、有参数、要 train/eval,它就是一个 Layer。而且遍历特例会繁殖(`LayerDict`/`Sequential`/用户自定义容器各要一份),Python 侧 `ModuleList` 本就是 `Module` 子类,直译过来的 `isinstance` 检查会静默返回 false。丢掉的 `pl.List` 方法用转发补 | `plan/foundations.md` §2.4 |
| R23 | 「不引入新的强制 C 依赖」是硬约束 | **取消。需要就引入,判据改为「边际成本」** | (人的决定)该规则把 §3.1 的下载能力和 §3.3 的图像解码逼进死胡同,是用一条数量规则替代逐案判断。新判据:先问我们自己那个已链着 libpaddle 的 `.so` 能不能顺手做(边际成本 ≈ 0),做不了就直接引入,但必须给出 5 Lua × 3 OS 的覆盖证据与降级路径 | `AGENTS.md` §9.1 |
| R24 | Insight7 `axis` 0-based 是「已发布库的既定行为」,只能绕 | **按 bug 修,改成 1-based** | (人的决定,「以后会顺手修复的」)同一个 Lua 绑定里切片已经是 1-based(`insight_lua.cpp:212-266` 的 `lua_spec_to_cpp`),Julia 绑定也做了 axis 转换(`Insight.jl:726-729`)—— 说明「绑定层负责转换」是它既定设计,Lua 侧 axis 属于**漏做**。库内部本就不自洽 | `plan/foundations.md` §3.4 |
| R21 | 集合类返回裸 Lua 表 | **`parameters()` 一类返回 `pl.List`** | `pl.List` 是 1-based,与 R6 天然一致;`filter`/`map`/`reduce`/`__tostring` 免费。**但边界明确**:热路径与框架内部小数据(`x:shape()`、`_wrap` 参数解析、生成代码)一律裸表 | `plan/foundations.md` §2 |
| ~~R25~~ | ~~分层:冷路径 vendored `argcheck`,热路径 `_wrap`~~ | **本条已被 R26 推翻,当天** | 当时只测了性能(2597 ns/call),**没测「能不能表达」**。见 R26 | — |
| R26 | (R25 的结论)冷路径 vendored `argcheck` | **不 vendor argcheck。取它的规则表 schema + `usage.lua`,自写 ~150 行 O(N) 生成器 `_args.lua`** | argcheck 对每条规则枚举「给了/没给/显式 nil」三态,共 **3^N** 条路径。实测 9 个可选参数即 1.37 MB 生成代码 / 840 ms,**10 个就 `control structure too long` 编不出来**。而 `Conv2D` 11 个可选、`Adam` 12 个、`DataLoader` 16 个(3^16 = 4300 万,**直接挂死**)—— **R25 说的「冷路径」就是这张表,那条建议在它自己举的每个例子上都不成立**。更讽刺的是这个指数是为「位置参数中间省略、靠类型猜」付的,**而 Python 根本不允许这么写**。去掉枚举后同样的机制:代码量 O(N),3 参数 403 ns(快 6 倍),17 参数 3.6 KB / < 1 ms | `plan/foundations.md` §4.5 §4.6 |
| R27 | 参数解析器是 paddle-lua 的内部文件 `lua/paddle/_args.lua` | **独立项目 / 独立 rock,paddle-lua 与 Insight7 共用** | (人的决定)基座的作用域**本来就该是跨仓库的** —— 否则用户在同一脚本里面对两套规则表方言和两种报错格式,而 Insight7 的 dtype 常量与 Place 构造器已经是 Paddle 命名,接口层对齐是这个生态的既定做法。连带:**`_wrap.lua` 从 P5 清单删除**(留着就是第二套参数处理,违反 C11);降级路径归解析器自己管 | `plan/foundations.md` §5.4 |
| R28 | (R26 的落地形态)自写 `_args.lua`,零依赖 | **先普查再写:类型判定层借现成的,只自写「调用约定层」(~200 行);库基于 Penlight** | (人的追加约束)「最好别轻易造轮子,如果有优秀的类似于 argcheck 的现代库也是可以接受的」。普查了 luarocks 上全部候选:`tableshape`(MIT,零依赖,类型对象**本身可调用**)、`typecheck`(MIT,argcheck 式,但只有位置参数)、`checks`(**C 模块**)、`ltypekit`(`number -> number` 柯里化签名,颠覆语法)。**没有一个提供「同一份签名同时吃位置调用与具名表调用 + 默认值 + usage」** —— 因为那是 **Python kwargs 的形状**,而 Lua 自己没有 kwargs。所以:缺的那 ~200 行自己写;**类型判定不自己写** —— `type` 槽定义成可调用契约,`tableshape` 的类型对象直接塞进去就能用,它是可选增强不是依赖 | `plan/foundations.md` §5.4.5 |
| R29 | 生成器「一条规则一个 upvalue」(argcheck 的做法) | **所有 per-rule 数据放进一个表 upvalue,生成函数的 upvalue 数恒为 2** | Lua 5.1 实测三道墙:**60 个 upvalue** / 200 个局部变量 / **N=122 时 `function or expression too complex`**。Paddle 的真实最大签名是 `ResNetBasicBlock.__init__` **43 参数(33 可选)**(`python/paddle/incubate/xpu/resnet_block.py:434`),≥30 参数的有 9 个、≥12 参数的有 156 个。43 ×(谓词 + 默认值)≈ 86 个 upvalue **> 60** —— **argcheck 即使没有 3^N 也编不出 Paddle 最大的那个签名。** 改成单表 upvalue 后实测:50 参数 7.4 KB / ~1 ms / 3.75 µs;N > 100 切「表形态」,实测 1000 参数仍能编译 | `plan/foundations.md` §5.4.6 |
| R30 | **vendor Penlight 受限子集**到 `lua/paddle/_vendor/pl/`(D25 / `foundations.md` §1.3) | **声明为 rock 依赖,全生态统一,不 vendor** | (人的决定)「pl 为默认依赖项,pl 在咱们所有的项目里面为地基级别的东西」。原方案四条理由:第 1 条(避开 `lfs`)在 R23 已作废,第 3、4 条是便利性,**只剩版本锁定** —— 而版本锁定不需要靠 vendor(rockspec 锁 minor + CI 跑一组 `pl.class` 语义测试同样挡得住,且升级路径是改一行而不是改 5374 行)。决定性的是原文自己写下的代价:vendor 后**系统 Penlight 与我们那份互不 `is_a`**。当 Penlight 成为**整个生态的地基**(paddle-lua / Insight7 / `argrule` / metrics / ocean 五个消费者),这个坑就从一条文档注意事项变成**每两个库之间各出现一次**。声明依赖让它彻底消失。代价:`luafilesystem` 进入传递依赖 —— 但**我们自己不 `require "lfs"`**,文件系统仍走 `paddle.utils.fs` | `plan/foundations.md` §1.3 |
| R31 | `shape` 一类参数写成三个类的联合 `{"table", "pl.List", "insight.Array"}`(本条是我几小时前刚写下的) | **判据是结构:`IntList` = `list_of("integer")` = 「是个容器 + 装的是整数」** | (人的原话)「反正需要是个容器」「而且装的是整数」。联合类型把「容器」硬编码成一张框架名单 —— 用户自己的 `Vector`、别人的 `array` rock、明天的第四种容器全被无理由挡住,而这正是 §4「零框架硬编码」要挡的。改成 `argrule.list_of(elem)` 组合子(探容器协议 + 逐元素套 `elem`)后,库里一个框架名都没有,`IntList` / `TensorList` 只是宿主注册的别名。**连带一个意外收获:元素逐个查把 `concat` 的调用歧义也消掉了** —— `concat{a,b}` 的 ② 解释里 `x = a` 是 Tensor 不是 TensorList,直接出局;`concat{{a,b},2}` 的 ③ 解释里元素 `2` 不是 Tensor,也出局。**所以「第一个参数是列表的函数必须写 `nonamed`」这条(同样是我上一版写的)作废** | `plan/argrule.md` §2.3 ⑧ |
| R32 | ~~(我上一轮临时加的)签名层表级选项 `sizeargs`~~ **① 已被 R33 再次推翻:整个不做** | **① `sizeargs` 降级为 paddle-lua 侧 ~10 行装饰器,不进签名层;② 元素是不是整数改在转换层 `if` + `error`,类型层只查「是不是容器」** | (人的两问)「`sizeargs` 之前有讨论过吗」——**没有,是我读到 `decorator_utils.py` 之后当场加的**;「我想的是在函数里面有个 if 判断如果有小数直接 error」。① 上游自己就是**装饰器**(`decorator_utils.py:406-437`),而且全 Paddle 只用在 **5 个函数**上(`ones`/`zeros`/`empty`/`randn`/`rand`)—— 5 个函数换签名层一个永久概念不划算,而签名层的卖点之一就是小;放宿主侧,将来上游改了改动止于一个文件,反过来(库里的概念想删掉)很难。② 元素检查下放的判据是**机械**的:**去掉它之后调用仍然只有唯一解释 -> 可下放**。`IntList` 满足(`zeros{2,3}` 的 ② 里 `2` 本来就不是容器);`TensorList` 不满足(`concat{{a,b},2}` 的 ③ 正是靠「元素 `2` 不是 Tensor」出局),所以它的元素检查留在类型层。下放不是妥协而是更好:table -> `vector<int64_t>` 那步**本来就要遍历 n 次**,类型层再扫一遍是查两遍;0-D Tensor 元素(上游允许,`creation.py:1831`)也只有那一层处理得了;报错还能带下标。**但必须 `error` 不许静默取整、必须指向调用点** | `plan/argrule.md` §2.3 §2.4 |
| R33 | (R32 的结论)`sizeargs` 降级为宿主侧 ~10 行装饰器 | **整个去掉 —— 上游的兼容糖一律不移植** | (人的判断)「用得少的东西,为了 API 简洁似乎就该去掉」。决定性的不是"用得少",是**上游加这个糖的原因在 Lua 侧不存在**:Python 要写 `zeros([2,3])`,又是括号又是方括号,所以加了 `zeros(2,3)`;而 Lua 的表调用本来就省掉括号,**`zeros{2,3}` 和 `zeros(2,3)` 一样长** —— 收益是 0,成本照付(两种写法各写一遍文档、`zeros(2,"int64")` 变成反直觉的错、多一条分支要测)。同一条理由把上游整层兼容装饰器都挡在外面:**291 处参数别名**(`concat(tensors=,dim=)`,`@param_one_alias`/`@param_two_alias`)、5 处变长 size、`reshape(2,3)`/`transpose(0,1)` 等专用装饰器。别名还有两个额外的坑:`concat{x=a, tensors=b}` 要复制 291 次「不能同时给」的检查(上游 `decorator_utils.py:181-184` 抛 ValueError);`dim`/`axis` 两个名字 = index 语义标注表两条记录,漏标一条就是静默 off-by-one。**代替方案是教学式报错**(`did you mean: paddle.zeros{2, 3}`),只在错误路径上,零运行时成本 —— **教一次好过永久养一个二义入口**。例外要逐个论证,判据是「这个写法在 Lua 里比规范写法更短或更清楚吗」,**理由不能是"上游有"** | `plan/api/README.md` §2.1.3、`plan/argrule.md` §2.4 |
| R34 | (R33 的范围)逐个判断上游哪些兼容糖要移植 | **整层不判断:`decorator_utils.py`(1451 行 / 30+ 装饰器 / 68 个模块 import)全部跳过** | (人的决定)「这东西就是 Paddle 为了 PyTorch 用户用得惯才搞的,lua 里面不用考虑这些,**我们 Paddle 框架就应该用自己的语法和规范**」。证据:全文 **51 处** `PyTorch`/`torch.`,docstring 直接写 `PyTorch: torch.block_diag(x,y,z)` / `Paddle: paddle.block_diag([x,y,z])`(`:923-940`);甚至有专门劝返 torch 关键字的 `forbid_keywords`(`:517-542`)。**关键证据:35 处 `wrapper.__signature__ = inspect.signature(func)`** —— 上游自己把规范签名保留在内层,所以我们的生成器读到的**本来就是**规范签名,**忽略这层是默认行为,不是额外工作量**。⚠️ 唯一要逐个确认的:少数装饰器可能不只改参数(`legacy_reduction_decorator` / `view_decorator`),判据是「壳只动参数、内层签名不变」,发现改了行为的记 OPEN_QUESTION,不默认放行 | `plan/api/README.md` §2.1.3 |
| R35 | (R34 的范围)只跳过 `decorator_utils.py` 那层壳 | **升为硬约束 C12:用户看得见的 API 一律用 Paddle 自己的规范,不引入 PyTorch 的命名与惯例** | (人的决定)「所以我们的 paddle-lua 也不要那些 PyTorch 的东西」。**壳挡不住全部** —— 一批 torch 风格参数已经进了上游的规范签名本身:`zeros(shape, dtype, name, *, out, device, requires_grad, pin_memory)`(`creation.py:1807`),而 Paddle 自己的名字在 `to_tensor` 里原样留着(`place` / `stop_gradient`,`creation.py:1124-1129`)。同一概念两套名字,只取 Paddle 那套:`stop_gradient`(非 `requires_grad`)/ `place`(非 `device`)/ `axis`(非 `dim`)/ `x`(非 `input`/`tensors`)/ `shape`(非 `size` 参数;⚠️ `Tensor.size` 是元素总数,Paddle 原生属性,不在此列)/ `place=CUDAPinnedPlace()`(非 `pin_memory`)。**`requires_grad` 必须挡住的真正理由不是洁癖:它与 `stop_gradient` 取反、默认值也反**(`False` vs `True`),两个名字并存时任何一次搞混都是**静默地训不动** —— 没有报错,只有 loss 不降。**边界:约束的是用户看得见的表面,实现层不受限**(GC 抄 Torch7 九层 D5、schema 抄 argcheck D30 照做)。`out=` 是能力不是命名,单独记 Q-19(倾向 v1 不做)| `plan/api/README.md` §2.1.4、`AGENTS.md` §1 C12 |
| R36 | 文档里到处写的 `paddle.f(x, { opt = 1 })`(位置参数 + 尾随选项表) | **① 没有「选项表」这个概念,只有一张参数表:`paddle.f{ x, opt = 1 }`;② 一张表内可以数组部分 + 具名键混用,同一参数给两次报错;③ 加 CI 扫文档** | (人的两句)「我觉得似乎 DataLoader 不应有额外的 `{}` 进行包装」「**你还不如直接 `{ds, batch_size=...}`**」。**这不是风格问题,那行按我们自己的规则跑不通**:`DataLoader(ds, {batch_size=64})` 是**两个实参的位置调用**,规则 #2 `batch_size:number` 收到一张 table,直接报错 —— 首屏示例是错的。`f(x, {…})` 恰恰是绝大多数 Lua 库的习惯写法,所以它会被**反复**写出来。修法不是逐处订正,是把混合表写进 `argrule` 的解析第 ① 步(数组部分按位置填前 k 条规则、具名键按名字填、重复即 error),语义与 Python「位置在前关键字在后」一致,于是**唯一正确形状就只剩 `f{…}` 一种**,没有第二种可选。⚠️ **教训:两种写法只差一个字符,人眼(包括我自己写 README、又反复读过多次)分辨不出来** —— 只能靠机器:`ci.md` 红线①b 新增 `args_no_opts_table.lua`,**且必须扫 `docs/`**,因为文档是用户抄走的第一份代码。连带订正:3 份 README、`overview.md`(4 处)、`03-codegen.md`、`11-io.md`(2 处)、`roadmap.md`、`07-serialization.md`、`research/reuse.md` | `plan/argrule.md` §2.5⑧、`plan/api/README.md` §2.1.5、`plan/ci.md` §6①b |
| R37 | 四种调用写法一视同仁,文档里随便用哪种 | **混合表 `f{x, axis=1}` 定为宿主文档的默认写法**,并由此追加两条连带约束 | (人的理由)「这种更符合 Python 那边的习惯,毕竟**大部分玩深度学习的都是从 Python 开始的**」。判据是**迁移成本**:`paddle.sum(x, axis=1, keepdim=True)` -> `paddle.sum{x, axis=1, keepdim=true}`,**只把 `(` 换成 `{`,别的一个字不动** —— 用户只需记住一条转换规则。连带(这才是真正值钱的部分):① **参数名必须与 Python 侧逐字相同**,否则「只换一个字符」的承诺当场作废 —— 这给 C12(不用 `dim`/`device`/`requires_grad`)补上了一个**用户视角**的理由,原来只有「语义会搞混」这一个;② **默认值也必须相同**,否则同一行代码两边行为不同,比报错更糟。③ 推荐混合表而不是「表内位置」`f{x,1,true}` 还有第二个理由:**Lua 数组不能有洞**,`{x, nil, true}` 的 `#t` 未定义,想跳过中间参数就没法写。⚠️ 与 Python kwargs 的不等价处必须写进用户文档:`nil` = 「没给」,表达不了显式 `None`(D30 的 3^N 后果)—— 上游是否真有这种参数尚未普查,记 **Q-21** | `plan/api/README.md` §2.1.5、`process/conventions.md` §3 §5.4 |
| R38 | 「Insight7 的 Lua 绑定 `axis` 改 1-based」(R24)是一次针对 Lua 的修补 | **升为通则:索引基准与内存序属于「绑定层」,不属于核心** —— Python 绑定 0-based / Lua 绑定 1-based / Julia 绑定 1-based + column-major,**同一个 C++ 核心** | 起因是我准备指出一个矛盾:「numpy 用户的更好选择」与 1-based 冲突 —— numpy 用户最贵的不是缺函数,是**索引重学**。去看 Insight7 目录后发现矛盾不存在:它已经是 `src/` + `bindings/{python,julia,lua}` 的架构,而 R24 当初的措辞就是"只改 **Lua 绑定**",本身已经暗含这条。**Julia 那一列是决定性证据:连内存序(column-major)都必须在绑定层处理,索引基准当然更是。** 通则化的好处是"每种语言用它自己的惯例",而不是强迫谁说别人的方言。**对本仓库的意义:我们依赖的「Insight7 Lua 绑定是 1-based」不是临时补丁,不会在 Insight7 加 Python/Julia 绑定时被回退** | `research/ecosystem.md` §3、`plan/foundations.md` §3.4 |
| R39 | 「零上游 Paddle 改动」是硬约束(C2) | **允许打补丁,但必须走 patch 文件、可还原** | (人的决定,2026-10-21 P0 开工时)「根据我对 paddle 的了解 一定会出现各种各样的bug 所以这个仓库 允许你自己对paddle打补丁 打补丁的方式 最好和paddle一样」。Paddle 自身惯例是 `patches/<lib>/xxx.patch` 文件 + cmake apply(`cmake/third_party.cmake`)。我们的补丁归档在本仓库 `patches/paddle/`,应用后与 `git -C $PADDLE_ROOT diff` 逐字节一致、可互逆还原。**原因**:`WITH_PYTHON=OFF + ON_INFER=OFF` 训练态无 Python 可能从未被编译过,撞上游 bug 是预期内的事;禁止打补丁会让项目在对堵在第 0 步 | `AGENTS.md` §1 C2、`AGENTS.md` §9 |
| R40 | SOT / 静态图编译 / script 模式按原计划推进(P15/P18) | **先不做,推到生态有需求再说** | (人的决定,2026-10-22)「SOT 静态图编译这种在纯python层的花里胡哨的东西 可以先不做」。理由:① 它是纯 Python 层的机制,Lua 侧没有等价物也没有迁移压力;② 动转静的核心价值(静态推理加速)已被 P8 `jit::Layer` 覆盖;③ 我们优先做「胶水层」(C ABI + sol2 绑定),把 C++ 后端暴露给 Lua 是零争议的第一步。**影响**:P15/P18 从 roadmap 主线降级为可选;D20/D21 保留但不再驱动排期。P3 生成器的 `index_semantics` 等仍按原计划做(那是胶水层的一部分) | `plan/roadmap.md` §2 P15/P18、`AGENTS.md` §2 D20/D21 |
| R41 | DataLoader 多 worker 按 Python 惯例支持多进程(P13) | **多线程即可,不搞多进程** | (人的决定,2026-10-22)「那个Dataloader 多个worker lua里面也没有必要多进程 多线程就够了 python的坑lua也没有」。理由:① Python 用多进程是因为 GIL + 解释器隔离,Lua 5.1/LuaJIT 的 lua_State 本来就是隔离的,Lanes 多线程天然无共享状态问题;② Windows 上 spawn 进程的开销和坑(LZ 已亲历)在 Lua 侧不存在;③ Lanes 的线程 + Linda 通道已经是现成的。**影响**:P13 简化 —— `num_workers=N` 直接用 Lanes 线程池,Linda 做结果收集,无进程模型、无 pickle 序列化、无 spawn 重进问题 | `AGENTS.md` §2 D7/D8、`research/dataloader.md` §9 |
| R42 | 生成器本身用 Python 写(原 C9:"生成器是开发期工具,可以用 Python") | **生成器全部 Lua 5.1 子集重写,开发期工具链也零 Python** | (人的决定,2026-10-23)「Paddle不是有代码生成机制吗 但是是用的python- 我希望我们的lua前端里面 代码生成全部用lua重新复刻 这样的话 没有了python 依赖其实就少了一项python了 用户的电脑上面不装python也可以用Paddle」。理由:① 原 C9 只保证**产物**无 Python,用户要的是连**开发期**都零 Python —— 改 yaml、升级 Paddle 重跑生成器这类场景同样不需要 Python;② **实测 `ops.yaml` 全文无锚点/多行标量/合并键**,纯 Lua 子集解析器 `yaml_subset.lua`(~300 行)足够,不需要完整 YAML 实现;③ Paddle 自己的 Python 生成器(`python_c_gen.py`/`codegen_utils.py`)**降级为行为参考与 CI 对拍基准**,不再参与构建;④ 零 Python 让「用户不装 Python 也能用 Paddle」从运行时承诺升级为全链路承诺。**影响**:`tools/gen/` 四件套全 Lua(`yaml_subset.lua`/`emit_capi.lua`/`emit_lua.lua`/`check_index_semantics.lua`);`AGENTS.md` C9 升级为硬约束;`ci.md` §6 ③④ 命令改 `lua tools/gen/...`;唯一保留 Python 的是 `tests/parity/` 对拍基准(CI 校验手段,非用户工具链);03-codegen.md / layout.md / overview.md / feasibility.md / conventions.md / WORKPLAN.md 已同步翻转 | `AGENTS.md` §1 C9、`plan/modules/03-codegen.md` §1 §2 §3.1、`plan/ci.md` §6 ③④ §7 |
| R43 | Tensor repr 的布尔字面量跟 Python 打大写 `True`/`False`(2026-11-26 的定案是「唯一文字差异是容器括号」) | **布尔一律小写 `true`/`false`** —— repr 值块与 `stop_gradient=` 头同一规则 | (人的决定,2026-12-09 REPL 实测)「true false 也改成和 lua 一致的小写吧 首字母大写是 Python」。C12 的精神是用户看得见的面用 Paddle/Lua 自己的规范,而布尔字面量在 Lua 里**本来就是小写**,大写是 Python/JSON 的写法。旧定案把「照 Python repr」延伸过头了:值块数据值得逐字符对齐,`stop_gradient=` 头是我们自己生成的一行,不是要和 Python 逐字符匹配的场合 | `lua/paddle/tensor.lua`(fmt_scalar / tostring_tensor)、`plan/modules/05-tensor.md` §4③、`docs/web/src/api/tensor.md` |
| R44 | `to_tensor` 无 dtype 时全整值推断 int64、含小数推断 float32(模仿 `creation.py:1729-1760` 的类型推断) | **默认 `get_default_dtype()`(float32),不再猜整数;要整数显式 `dtype = paddle.int64`** | (人的决定,2026-12-09)「to_tensor 这个默认解析成啥类型比较好……lua 这边只有 number 的话本质上就是小数……使用者也看不到内部状态到底是整数还是小数」。Python 的 int64 推断信号是**字面量的类型**(int 与 float 是不同类型),而 Lua `1 == 1.0`、5.1/LuaJIT 的 number 全是 double,5.3+ 的 integer 子类型对 5.1 子集代码库不可见且会把同一份代码的推断按解释器版本分裂 —— 信号根本不存在,伪造它就是静默 off-by-dtype,错误在很远的下游爆(`mean` 静默取整、`linear_v2` 的 int64 kernel not registered)。显式 dtype 把错误拉近到调用点 | `lua/paddle/top_ops.lua` to_tensor_impl、`spec/to_tensor_spec.lua`、`spec/top_ops_spec.lua` |

---

## 2. 决策理由(按主题)

### 2.1 为什么全部用 sol2 而不是裸 C API / FFI(D1)

绑定层开销 50-200ns,kernel 启动 1-10µs。**差 1-2 个数量级。**
为了省这个而维护 FFI + sol2 两套绑定,是典型的过早优化。
sol2 的类型安全和元表管理能力值得这点开销。

### 2.2 为什么还要 C ABI 中间层(D2)

三条,任一条都够:
1. sol2 是重模板库,绑 2000+ 算子的 TU **×5 个 Lua 版本**重编 = 编译时间灾难。中间层是纯 C,只编一次
2. C++ 异常不能穿过 Lua 的 `longjmp`(5.1/LuaJIT 尤甚)→ 必须有一层强制转 status
3. 将来某个 Lua 版本 sol2 不支持时(如 5.5),可绕过 sol2 直接接中间层

### 2.3 为什么砍 5.5(D4)

sol2 无 `compat-5.5.h`;上游 3 个 issue 全 open(#1721/#1723/#1747,最新 2026-02)。
且失败形态很坑:`lua_version.hpp:105` 会让 `SOL_LUA_VERSION=505` 一路放行,
**在真正用到 5.5 变更过的 C API 时才炸,表现为一堆莫名编译错误而非清晰报错。**

代价近乎为零且可逆:中间层是纯 C ABI,将来加 5.5 有两条路(等 sol2,或 5.5 单独走裸 C API),
**架构上不需要为 5.5 预留任何东西。**

### 2.4 为什么 Lanes 强制依赖(D8)

可选依赖 → Tensor 双表示 → 两条代码路径 → 各自测试 → 用户 bug 环境发散。
强制依赖 → 单一表示,少一个 M0 验证项。
代价只有发行包体积,Lanes 是纯 C++ 无外部依赖小库。

### 2.5 为什么优先级里 B 优先于 A(D12)

**测不了的代码即使"直接能抄"也是负债。**
它以"已完成"姿态进入代码库,在第一个真实用户手里炸。
典型例:单卡 `all_reduce` 等于恒等映射,**永远看起来是对的**。

A2(要重写)的成本是**看得见的时间**;B2(测不了)的成本是**看不见的债**。
**宁可先付看得见的。**

### 2.6 为什么统统 1-based(D13)

1. 混合方案的认知负担**是持续的** —— 纯 1-based 只学一次,混合方案要在每个调用点判断
2. Torch7 先例:切片、`dim`、返回的 index tensor、`ClassNLLCriterion` target 全 1-based,活了很多年
3. 边界在库里(生成器一处转换),不在用户代码里

**代价(已知且已接受)**:
- (a) 需人工维护 index 语义标注表,**长期成本**,必须配 CI 强制
- (b) 跨语言数据互操作会碰壁(Python 存的 label 是 0-based)
- (c) **但 1-based 下 `label==0` 本身非法 → off-by-one 从静默变成可检测**

### 2.7 为什么先主框架、Ocean/Metrics 排 M3(D11)

除了依赖方向,还有一条:
**Ocean 和 Metrics 是核心层 API 质量的验收器。**
先写它们,只会用一个还没定型的底座试错;
核心稳定后再写,它们能诚实暴露 API 缺口,而不是让核心去迁就它们。

### 2.8 为什么 trace 先于 script(D20)

script 需要读源码 → 引入"用户必须提供未加密源码"的契约。
trace 零源码依赖。

**把约束限制在自愿使用的高级功能里,而不是让它污染基线能力。**
加密分发的项目照样能用基线静态图。

### 2.9 为什么要指定一个"生态基座"(D23–D26)

Lua 的标准库极小:没有类、没有 list、没有跨版本兼容层、没有安全的 table 字面量读取。
**不指定基座的后果不是"多写点代码",是"最后有三套 class、两种 list"** ——
`nn.Layer` 一套、`optimizer` 一套、`dataset` 又一套,互相不认。

选 Penlight 的价值**不在省代码,在于让所有模块的对象长得一样**,
并且让用户已有的 Penlight 知识直接可用。

选 Insight7 的价值在于它的 Lua API **本来就是照着 Paddle 设计的**
(dtype 常量、Place 构造器、字符串切片、`_wrap` 三模式),
换任何别的数组库,用户都要同时记两套写法。

~~⚠️ 代价是一个真实的阻塞项:Insight7 的 Lua 绑定 `axis` 是 0-based。~~
✅ **已解决方向(2026-08-03,人的决定):按 bug 修 Insight7,改成 1-based,
「以后会顺手修复的」。成员索引与维度索引都要 1-based。**

它成为一等公民之后,用户会在同一个脚本里写 `ins.sum(a, 1)` 和 `paddle.sum(t, 1)` ——
这两个 `1` 含义不同,正是 D13 要消灭的静默 off-by-one。
但这不是「Insight7 的设计」而是「Lua 绑定的遗漏」:
同一个绑定里切片已经是 1-based,Julia 绑定的 axis 也已转换。
详见 `plan/foundations.md` §3.4。**待拍板 P1 关闭,Insight7 的一等公民定位(D26)不再是有条件的。**

### 2.10 为什么取消「不引入新的强制 C 依赖」(R23)

这条规则的问题不在严格,在于它是**数量规则**:它把所有 C 依赖当成同一件事。
实际上代价差得很远 ——

- 往我们**已经存在**的那个 `.so` 里加一个函数:边际成本 ≈ 0
- 新增一个 rock:边际成本 = **5 Lua 版本 × 3 OS = 15 个构建组合**,永久

按数量禁,结果是为了守住"0"而把下载(P12 §3.1)和 JPEG 解码(P12 §3.3)
硬拗成"调外部 curl"、"v1 只支持二进制原始格式" —— **代价转嫁给了用户,而不是消失了。**

新判据见 `AGENTS.md` §9.1。**取消的是禁令,不是成本核算。**

被这条解禁的两件事:
| 能力 | 之前的形态 | 现在 |
|---|---|---|
| HTTP 下载 | 调外部 `curl`,或让用户手工下载 | `luasocket` + `luasec`,**Q-08 的风险大幅下降** |
| JPEG/PNG 解码 | v1 不支持,延到 M2 | 可在 v1 做,**ImageNet 级数据集不必等 M2** |

### 2.11 argcheck:为什么最后是「取形不取实」(R25 -> R26)

人的判断是:「argcheck 更全更好用,就是过时而且硬编码了 Torch7」。
实测下来**三个词全不准**,但**不准的方向和我第一次给的结论也不一样**:

| 人的印象 | 实测 |
|---|---|
| 硬编码 Torch7 | **不成立。** 耦合共 32 行、2 处,且 `env.istype` 上方原注释就是 `-- user configurable function` |
| 过时 | **不是过时,是在 Windows 上从来没能用。** `graph.lua:13` 用 `tostring(t):match('0x…')` 取地址,MSVC 的 `%p` 不带 `0x` -> 带默认值的规则集必崩。改 2 行,上游全套测试通过 |
| 更全更好用 | **声明式接口确实好,求解器不行。** 见下 |

#### 翻案的形状值得记住

第一次的结论是「vendored,冷路径用」,依据是性能:2597 ns/call vs `_wrap` 420 ns，
和小 kernel 同量级,所以「热路径不能用,冷路径随便用」。

**这个推理本身没错,错在它把注意力锁死在性能这一个维度上。**
性能数字难看但可接受,于是我停在了「划一条线」上,
没有再问一句**「冷路径的那些函数,它到底编不编得出来」**。

答案是编不出来。argcheck 对每条规则枚举三态、共 3^N 条路径:

| 可选参数 | 生成代码 | 结果 |
|---|---|---|
| 8 | 267 KB | 能编 |
| 9 | 1.37 MB / 840 ms | 能编,已经离谱 |
| **10** | 3.1 MB | ❌ `control structure too long` |
| **16**(`DataLoader`) | — | ❌ **挂死** |

而 `Conv2D` 11 个可选、`Embedding` 11 个、`Adam` 12 个、`LSTM` 13 个、`AdamW` 15 个。
**「冷路径」这个词指的就是这些类。**

**教训:一个方案被否,可能有多个独立的理由,而找到第一个「可接受的缺点」
会让人停止寻找第二个。「多慢」是程度问题,「能不能表达」是有无问题 ——
应该先问有无。**

#### 但代码生成这个机制是对的,要留下

argcheck 的思路是:把「遍历规则表、逐个查类型」这件解释式的工作
在**定义期**算完,产出直线源码,`loadstring` 编译,`debug.setupvalue` 注入默认值。
运行时规则表已经不存在。**这是好技术,我们保留。**

它真正的两个错误是:
1. **只特化了控制流,没特化类型判断** —— 生成的代码里还在调 `istype(x,"number")`
   这个解释期函数,70% 的运行时开销在这。既然都生成代码了,最该内联的就是它
2. **3^N 枚举** —— 为「位置参数中间省略靠类型猜」付指数代价,
   而这个功能 Python 根本不提供,我们的用户既不会写也不该写

去掉②、修掉①,同一个机制:3 参数 403 ns(快 6.4 倍),17 参数 3.6 KB / < 1 ms。
**代码量从指数变线性和速度快 6 倍是同一个原因。**

#### 所以最终形态

- **schema 照抄** argcheck(`name/type/default/defaulta/defaultf/opt/check/help`)—— 设计是好的,而且知识可迁移
- **`usage.lua` 移植**(151 行,BSD-3,保留版权头)—— 错误信息和 help 渲染重写没有价值
- **求解器自写**(~150 行)—— 只做「尾部省略 + 具名表」两条 O(N) 路径
- **`_wrap` 保留** —— `_args` 依赖 `debug` + `loadstring`,沙箱宿主里不通,
  这时降级为解释式实现。**这是 `_args` 比 argcheck 多出来的一件事**
- **不做重载引擎。** 类型分派用**函数体里的 `if`**,直译上游的 `isinstance` 链;
  参数校验层只需要 `type` 支持**联合类型**。理由:`to_tensor` / `reshape` 这些函数的
  候选「变体」**参数列表是一样的** —— 那不是重载,是联合类型 + 行为分支。
  且 Python 语法写不出 Torch7 那种前置可选参数,**Paddle 里不存在参数列表不同的重载**
  (`foundations.md` §4.8)
- **生成的 2000+ 算子不调 `_args`** —— 构建期展开,但**共用同一份 schema 与错误信息格式**(C11)

### 2.12 为什么 Scalar 类 attr 在 C ABI 层用 `double` 表示(墙 #2,2026-10-24)

**决策:Lua(唯一 double)传 double 给生成算子;调用点 `paddle::experimental::Scalar(double)`。
不引入 pd_scalar 结构体、不做 int/float 分派。**

依据(全部从上游源码读到):
1. **Python 侧按类型分派**:`paddle/fluid/pybind/eager_utils.cc:2541` `CastPyArg2Scalar`
   对 int → `Scalar(int64_t)`、float → `Scalar(double)`、bool → `Scalar(bool)`、
   Tensor → `Scalar(Tensor)`。
2. **phi kernel 消费不看内部 dtype**:kernel 统一 `scalar.to<T>()` 取值
   (`arg_min_max_kernel.cc:165`、`arange_kernel.cc:64-66`),不分支 internal dtype,
   所以「Scalar 里存的是 int64 还是 double」对计算结果无影响。
3. **ScalarBase 支持 double**:`paddle/phi/common/scalar.h:31` variant 含
   int/float/double/bool/complex/字符串,double 是合法存储类型。

因此 Lua 传 double 与 Python 传 int/float 结果等价——这是「编造接口」与「有出处的等价替换」的边界:
编造的是「Lua 侧有个 int 和 double 的区分」,等价的是「double 进 Scalar,消费端统一 to<T>()」。

**翻案条件**:若某 kernel 出现 `if (scalar.dtype() == ...)` 分支(消费端查内部类型),
本决策作废,需回到按类型分派。目前 533 算子普查无此类 kernel。

---

## 3. 待拍板(需要人决定,智能体不要自行决定)

| # | 问题 | 选项 | 倾向 |
|---|---|---|---|
| ~~P1~~ | ~~Insight7 的 Lua 绑定 `axis` 是否改成 1-based~~ | — | ✅ **已拍板(2026-08-03):改。** 人的原话:"Insight7 的 bug 以后是要修的,以后会顺手修复的,**成员索引和维度索引都要 1-base**"。按 bug 修(不是 breaking change),在 Insight7 仓库的 Lua 绑定里改,**顺手做、不专门排期,但要在 P12 之前完成**。落地细节见 `plan/foundations.md` §3.4,记为 R24 |
| P2 | 多卡测试环境何时具备 | — | 无环境则 `distributed` 一行不写 |
| P3 | 自研静态图第一版是否碰控制流 | 碰 / 不碰 | 建议不碰(trace 先行) |
| P4 | 源码契约走纯君子之约还是 + `string.dump` 验证 | — | 建议后者,待 M0 #20 |
| P11 | **上游若把 `axis` 正式改名 `dim`(他们已经在加别名了),我们跟不跟?** | 跟 / 不跟 | **建议不跟。** C12 挡的是"不引入 PyTorch 那套",这条挡的是"也不要盲从上游未来的漂移"。理由是我们已经对用户承诺了两件事——**1-based 索引**、以及**与 Python 只差一个字符的迁移规则**(R37)——改名会同时打破这两个。所以「Paddle 风格」要钉死为「**2026 年这个时点的 Paddle 规范签名**(`__signature__` 里那份,不含兼容壳)」,而不是"跟着 Paddle 走"。**上游是参考,不是主人。** 这条现在不拍也行,但 P3 生成器开工前必须有答案 |

---

## 4. 补充待拍板事项

| # | 事项 | 现状 |
|---|---|---|
| ~~P5~~ | ~~`state_dict` 容器下标破例为 0-based(R15)是否认可?~~ | ✅ **已认可(2026-08-03)。** 认可理由(人):"确实是被迫的 0-based,不过一般人也不会去看权重里面的东西"。已写进 `plan/modules/09-nn.md` §3.5 |
| ~~P8~~ | ~~`_args` 是否做成独立 rock~~ | ✅ **已拍板(2026-08-03):做。** 人的原话:「Insight 的那个解析器还是太简陋了,我打算弄一个单独的解析器项目,然后给 paddle 和 Insight 用」。记为 R27,落地细节见 `plan/foundations.md` §5.4 |
| ~~P10~~ | ~~解析器叫什么名字~~ | ✅ **已拍板(2026-08-03):`argrule`**(我建议的是 `argsig`,未采纳)。`local rule = require "argrule.rule"` 之后 `rule{...}(f)` 读起来是完整一句话;luarocks 实测未被占用;不含任何框架名。连带:`plan/argsig.md` -> `plan/argrule.md`,rockspec 依赖项改名。**剩下的动作:去 luarocks 占位** |
| P6 | P18 script 模式若工期紧张,是否同意直接砍掉? | 建议同意 —— trace 模式已覆盖绝大多数场景,做半个比不做更糟 |
| ~~P9~~ | ~~解析器「基于 Penlight」,那 Penlight 还 vendor 吗?~~ ✅ **已拍板(2026-08-03):不 vendor,全生态声明 rock 依赖。** 人的原话:「pl 为默认依赖项,pl 在咱们所有的项目里面为地基级别的东西」。记为 R30。~~原文:** Penlight 的 rockspec 声明 `luafilesystem`(已核实 `penlight-dev-1.rockspec:31-34`),而 §1.3 决定 vendor 正是为了避开 `lfs`。解析器声明 rock 依赖 + paddle-lua 继续 vendor = **生态里两份 Penlight,违反 C11** | **建议 A:两边都改成声明 rock 依赖,不再 vendor。** 代价是多一个 `lfs`,但 R23/D28 已取消「不引入 C 依赖」禁令,而 vendor 的三条理由里有两条是冲着 `lfs` 去的 —— 前提没了,结论也该重估。**拍板前按 A 写**~~(结果就是 A)(`plan/foundations.md` §1.3 §5.4.2) |
| P7 | **(R30 后改写)** Penlight 既然是 rock 依赖,版本区间怎么定? | 建议 `>= 1.13, < 2.0` + **CI 跑一组 `pl.class` 语义测试**(`_create` / `_class_init` / `call_ctor` 的 `super` 注入)。`pl.class` 若改了 `_create` 语义,我们的 `nn.Layer` 会**静默**坏掉,不是编译错误 —— 靠版本号挡不住,只能靠测试挡 |
