# PhyCore 原生运行时

## 旧接口迁移

新场景把公共模型交给 `phymeo.sim.solvers.SolverPhyCore`。CPU 默认通过仓内
`mujoco_tyx` 执行，CUDA 默认使用原生 PhyCore，显式设置 `use_mujoco_tyx=True`
可选择 TYX CUDA。只有原生 CUDA 需要匹配的 Host、CUBIN 和策略清单。

旧版 `PhySolveRuntime`、`PhySolvePayload`、`PhySolveInputError` 及配套外部前端已退役。
已有低层集成用 `PhyCorePayload.from_sources` 读取匹配的载荷清单，传给自主编译模板绑定的
`create_runtime(payload=...)`。该入口与 `create_phycore_runtime` 共用实现。
处理低层输入错误使用 `PhyCoreInputError`。旧前端模型、原生 MuJoCo 对象和旧载荷均需重新准备。
复核旧实现时使用两个仓库共有的历史提交 `39258056`，旧版安装记录见 [a8 归档](../archive/reports/phycore-a8-20261117.md)。

当前产品路径先由 PHYMEO 公共 builder 编译场景，再由 `SolverPhyCore(model)` 选择后端并持有执行状态。Python 使用同步 `step`，P2PE 通过同一求解器取得 `batch_execution()`。PHYMEO 自主编译的模型使用仓内多体准备代码，原生 CUDA 另加载 codedev 的 Host 和目标架构 CUBIN。以下低层运行时与 frontend 记录也涵盖旧版本。[公共模型与求解路径](../architecture/public-solver-path.md)

PHYMEO 通过 `phymeo.compile_phymeo_native` 生成原生场景编译结果，
`PhyCoreRuntime` 据此创建设备模型和双 bank。
CPU LLVM 使用仓内 `phymeo._multibody` 准备数据并调用 `mujoco_tyx`。原生 CUDA 的 schema 4 载荷也使用仓内模型准备，由调用方显式传入 Host 绑定。标准安装从 dev9 起只需配套 TYX。复现旧 schema 1/2 CUDA 载荷时，另装 `phycore-tyx-frontend==0.0.0a25.dev1`。安装测试通过
`PHYMEO_PHYCORE_SOURCES` 指向当前 payload manifest。manifest 记录 Host 和
六个 CUBIN 的相对路径及 SHA-256。
每个 CUDA 设备实例绑定一组 CUBIN。加载 Host 前校验目标架构和设备的二进制兼容性。
同一进程仍只能加载一组原生载荷。

## Python 版本与原生扩展

| 运行方式 | 版本要求 |
|---|---|
| 安装 PHYMEO 基础包、运行 HOST 示例 | Python 3.11 及以上，另需兼容的 NumPy |
| 独立使用 `SolverPhyCore` 的 TYX CPU 路径 | 需对应版本的 TYX 和 LLVM 依赖，不加载原生 CUDA Host |
| 加载当前原生 PhyCore CUDA Host，包括直接从 Python 调用 | 标准 CPython 3.13.x x86-64（cp313，启用 GIL，非调试版） |

构建环境锁定的补丁号不限制宿主的补丁号。自由线程构建（cp313t）即便临时启用 GIL 也不兼容。
排查时请在加载 Host 的进程内检查 Python 版本，外部启动器可能使用另一个解释器。
嵌入 P2PE 时还需满足 SDK 自身的 Python ABI 要求。切换外部虚拟环境不会替换宿主内嵌的解释器。

版本回归时，在各解释器的独立环境安装同一份 wheel，按[机械臂示例](../../README.md#用公共-python-接口推进一步)
分别使用 `SolverArticulation` 和 `SolverPhyCore`。验证原生 CUDA 时，在两个标准 cp313 补丁版本
下将 `PHYMEO_PHYCORE_SOURCES` 指向同一份载荷清单，核对实际加载的 Host 路径、散列及推进结果。
仅检查包的 Python 版本声明或模拟版本号无法验证扩展加载。

## PhyCore AOT 平台 wheel

PhyCore 平台 wheel 的安装依赖采用原生载荷校验所用的 TYX 精确版本。安装器可据此为平台 wheel 选择完整配套。普通源码包沿用各后端的可选安装契约。

在 CPython 3.13 x86-64 和配套 TYX 环境中运行
`python scripts/build_phycore_aot_wheel.py --output <新目录> --cuda-arch 86 89 120`。
Windows 交付构建用 `TYX_VCVARS64` 指定 MSVC 的 `vcvars64.bat`，CPU AOT 内核使用 MSVC OpenMP 运行库。显式 CUDA 目标使用 NVRTC 离线编译。省略时使用本机 CUDA 设备选择目标。构建器在独立 staging
中把 PhyCore 自有计算内核替换为 CPU 和目标 SM 的 AOT 入口，保留宿主执行代码。
用户安装与系统匹配的 wheel。运行时在第一次推进或 CUDA Graph 捕获前验证
并加载所选设备的程序，复用已安装的文件和进程级 owner。实例的
`kernel_execution` 披露 `aot`。普通源码开发使用 `jit`。
CPU 逐子步 PD 与测量使用同一后端选择：平台 wheel 加载随包程序，源码开发使用 LLVM。
平台 wheel 同时包含 PHYMEO 的模型准备代码和 `mujoco_tyx` 求解器。AOT 清单覆盖 PHYMEO 自有的 PhyCore 辅助内核。
加载器通过 TYX 的公开 `KernelSet` 管理随包装入的内核。导入边界只允许
`backends/_phycore_aot.py` 从 `tyx.aot_package` 具名导入这一接口。

## 产品 CPU 步进与公共求解接口

公共 Python 路径从 `phymeo.sim.ModelBuilder.finalize()` 得到模型。
`SolverXPBD` 与 `SolverPhyCore` 都通过 `solver.step(a, out, control, contacts, dt=dt)`
推进。调用方在 `StepReceipt` 接受后交换输入和输出状态。

P2PE 创建 `SolverPhyCore` 实例后，通过 `solver.batch_execution(contract_version=1)` 使用 CPU 批量执行接口。
PHYMEO 的自主编译器准备一次模型，并为两个状态缓冲区分配数组。
每个缓冲区各绑定一个共享这些数组的 `mujoco_tyx.Data`，在 CPU LLVM 上用
`mujoco_tyx.forward` 初始化、用 `mujoco_tyx.step` 推进。默认算法为 CG，
显式求解选项仍由编译模型决定。`configuration_info()` 返回实际的
`engine="mujoco_tyx"` 与 `cpu_mode="cpu_llvm"`。旧版 DLL 返回的 implementation
属于 P2PE 兼容标识。P2PE 保留事务、测量及局部 reset 入口。

CPU 和 CUDA 使用同一目标合成，按模型编译的仿射关系将主指目标传递给从指驱动。
reset 恢复所选 world 的主目标与原生控制输入，未选 world 保持已发布观测。
借用字段复用 `RuntimeStorage` v1，设备标记为 `cpu`，stream 为 `None`。
候选操作在接受前保持已发布 bank。局部 reset 恢复所选世界的初态，保留未选世界
的位姿、时间和接触观测；接触力取自原生约束输出。控制字段是原生 actuator 输入。
P2PE C ABI 的 CPU 配置与安装验收单独推进。

## 雅可比格式和运行容量

自主编译使用整场景的速度自由度数 `nv`。每个自由根贡献 6，固定关节贡献 0。
显式设置 `jacobian="auto"` 时，`nv <= 32` 使用稠密格式，超过 32 通常使用稀疏格式。
若跨分支腱传动惯量要求稠密格式，编译器还会检查 frontend 是否支持相应稀疏输入合同。
`nv > 60` 时，省略雅可比选项或选用 `auto` 都会请求稀疏格式；输入合同不满足时报告错误。
CPU 接受显式 `dense`。CUDA 的稠密求解载荷支持 `nv <= 60`，超出时显式 `dense` 在编译时报错。
例如四台机器人共 79 个速度自由度时，可以保留所有机器人，在 CPU 或 CUDA 上用 `auto` 编译。
CPU 和 CUDA 运行时均可通过只读属性 `effective_jacobian` 查询已编译模型实际使用的
`dense` 或 `sparse`，包括编译选项中省略 `jacobian` 的情形。该属性只读主机元数据。
完整的冷配置读回 `configuration_info()["solver_options"]["jacobian"]` 返回同一结果。

`njmax` 是每个环境的约束行容量。`nconmax` 给每个环境分配接触池额度，整批共享槽数为
`naconmax`。运行中分别检查共享接触计数 `nacon`、碰撞候选计数 `ncollision` 和每个环境
的约束行数 `nefc`。正数超限时错误信息给出计数名称、观察到的峰值和对应上限，该候选步不会发布。
调整触及的上限后重新编译。CPU 自主标量模板在活动标量关节超过 60 且省略 `njmax` 时，
从 256 行起，为每个有限位的关节和每个有摩擦损失的关节各多预留一行。显式容量优先。

## 保留固定连杆、碰撞网格和仿射驱动

自主固定底座编译在主机保留原始连杆树和碰撞从属。不带独立 DOF 的节点继续出现在
原生模型、几何映射和公开位姿字段。自主 URDF 编译读取 STL、Wavefront OBJ 和
MuJoCo 二进制 MSH。OBJ 可以使用三角面、四边面和相对顶点索引。四边面沿第一、
第三个顶点相连的对角线拆分。顶点和三角形进入装配，使用配套
SciPy 生成原生凸包面和顶点相邻面。面表只在编译时生成，Native Host 在设备
使用既有碰撞实现。比较模式下原始网格顶点使用原 geometry 坐标系。
URDF 模型的 mimic 等式描述独立约束关系，follower drive 绑定同一个目标列，
保留各实际 actuator 的限力与测量。连杆有直接子元素 `<inertial>` 时使用给定的质量、质心和惯量。
缺少该元素时，可从球、盒、圆柱或上述实体碰撞网格按 1000 kg/m³ 推导。
导入器先应用网格缩放。URDF 的 STL 沿用有向四面体积分。新接入的 OBJ 和 MSH 按
MuJoCo 默认的 `legacy` 网格惯量算法计算：先从三角面面积求参考中心，再用各面与中心形成的
四面体体积绝对值求质心，在该质心处计算质量和惯量。对非凸网格，这一约定可能计入重叠体积。
随后按碰撞几何的局部位姿变换到连杆坐标系，合并同一连杆的各碰撞体。
推导体积惯量要求可用的体积。导入只读取原始资产。
编译时为 world-welded shape 冻结世界位姿和几何索引，两个 bank 的冷初始化据此
设置原生几何位置与旋转。该规则覆盖固定连杆上的台面并与原生运动学的静态跳过一致。

### MJCF 网格资产

自主 MJCF 编译接受 `<asset><mesh>` 定义及 `<geom mesh="名称"/>` 引用。
网格可来自 STL、OBJ、MuJoCo 二进制 MSH 或 XML 内的 `vertex` 和 `face` 数组。
只给顶点时由三维凸包生成三角面。查找本地文件时，`compiler.meshdir` 优先于
`assetdir`；省略两者时从模型所在目录查找。几何局部坐标先减去 `refpos`，
再应用 `refquat` 的逆旋转和逐轴 `scale`。负缩放产生镜像时同步调整三角面绕序。

多个 geom 可以引用同一个网格资产，各自保留名字、位姿和接触身份。
独立使用自主模型编译器时，编译期依赖见
[`requirements/phycore-compiler.txt`](../../requirements/phycore-compiler.txt)。
`contype="0" conaffinity="0"` 的 geom 保留在几何描述中，不产生碰撞。
按 geom 推导 body 惯量时，`inertiagrouprange` 决定哪些 geom 参与计算，
包括组号符合条件的纯视觉 geom。显式 geom 质量优先于密度；未指定两者时使用
1000 kg/m³。此处涉及网格几何与动力学，纹理或渲染器的显示能力另行验收。

## 自主模型的隐式速度积分

自主编译为模型保留显式 Euler 或 implicitfast 选项。后者要求 frontend a14
提供的 implicitfast 输入合同，准备时写入原生 Option，复用既有 Host 的速度导数、
惯量因子分解及双 bank 工作区。Euler 保持默认行为。

## 自主机器人与自由对象同场

a15 frontend 接收标量 URDF 关节树及追加的自由球／盒。原有标量的 q、DOF、控制索引
保持不变。自由对象各有独立惯量分块，并与机器人使用同一模型、碰撞候选和状态 bank。
固定底座混合场景可使用 implicitfast 的固定四子步 Graph。标量驱动通过现有事务更新。
冷更新按当前流快照需修改的三个模型数组，事务失败按原流程回滚。已应用参数的读回
只记录成功提交的标量值，Graph 和状态缓冲的 owner 保持原样。

标量关节参数合同 v1 扩展同一事务。主动位置与速度增益保留配置值，速度模式
仅激活速度增益，none 和 effort 模式停用 PD。模式不会覆盖任何 world 的目标，
effort 命令仍由外加广义力输入。标量摩擦更新到原生 `dof_frictionloss`，
与 armature 派生量共用求解前验证、单次发布和回滚。冷更新只快照发生实际变化
的原生数组，Graph 保留同一数组地址。

## 自主浮动底座分支编译

编译沿用浮动 URDF 导入器的根质量、局部 COM、主惯量与独立惯量轴方向。
frontend a13 要求 scalar input contract 4。原生根存储原点位置、WXYZ 四元数、
世界系原点线速度和根本体角速度。公开观测和写入沿用世界系 COM 线速度与
世界系角速度，在已准备的 FREE 根转换与 body 观测边界完成投影。

编译时把 COM Jacobian 的根列转换到原生速度坐标后求参考惯量和约束权重。
根与所有子关节共用同一原生惯量分块，60 DOF 上限包含根的 6 DOF。
动作仍绑定各独立标量 actuator。状态、观测双 bank 与局部 reset 继续由原
运行时持有，使用下文的分支接触样本恢复规则。编译不增加常规 step 或 reset
的主机传输。

已有固定四子步 Graph 也可为自主编译的浮动分支树捕获两套 bank。准入在
`prepare_step_graph` 检查自主编译类型、自由根和原生叶分支数。捕获和重放
沿用已有 Host 与 TYX 资源边界，reset 仍按原事务独立执行。

### 浮动连杆的非对角惯量

自主 PhyCore 编译遇到无法由紧凑模型表示的 link-frame 惯量积时，转入
已有的保留连杆装配。主惯量和独立的惯量轴四元数进入原生 `body_inertia`
与 `body_iquat`，在连杆坐标中重构完整惯量张量。连杆原点、质心、关节轴和
碰撞坐标仍采用 URDF 的原值，URDF 的被动阻尼和摩擦仍按原关节名绑定。
紧凑入口只报告这类表示缺口，质量、正定性和惯量三角条件继续由完整模型校验。
此路径沿用 PhyCore 的已有 ABI 与载荷。

## 自主固定底座分支编译与 reset

自主 URDF 编译沿用 PHYMEO 的关节 frame 和 COM 动力学。该配置选用深度优先的
原生编排，公开关节、形状和 body 身份通过既有名称映射。参考惯量包括 armature，
共享祖先的非对角项由 COM Jacobian 和连杆惯量共同决定。各独立运动子树分别绑定
PhyCore 原生惯量分块。frontend a12 提供 scalar input contract 3。

分支配置在 commit 保存已验证的初始接触样本。由接触观测 owner 管理，每条初始
接触占 116 字节设备空间，另有 4 字节计数。准备时读回一次计数。
常规 step 仍发布该次求解的实测接触。单独 reset 继续执行原生 forward、容量、
索引和有限值检查，选中 world 的公开接触读回使用初始样本，未选 world 保留原样本。
样本行的全局顺序没有稳定性保证。与状态编辑合批时发布 forward 实测数据。
recommit 随候选资源重建初始样本。求解器继续独占原生状态，reset 热路径无新增 host 传输。

## 自主固定底座单关节 URDF

固定底座入口复用 PHYMEO 的 URDF 标量树与连杆惯量导入。将原始或快照 URDF 降低为
一个限位滑动／转动关节，保存底座、移动 link、碰撞体和源关节 identity。
模型零位与 authored 初态分离。初始 q、qd、广义力和 PD ctrl 写入两 bank，
每个 bank 在发布前执行原有 Host forward。PD 参数与接触/关节参考权重在编译时准备，
动作、设备验证和 reset 复用现有执行及发布路径。共享驱动参数修改须通过 Stage 重提。
当前覆盖静态几何与球/盒碰撞、Euler CUDA direct，配套 frontend a10 与 TYX 0.2.0a1。

## PHYMEO 自主自由刚体编译

`compile_phymeo_native` 接收已验证的原生球／盒及静态几何描述，解析质量和主惯量，
绑定编译后的 body、geom 与来源身份。显式质量优先，盒尺寸采用半尺寸。
自由根使用原生 WXYZ，初始速度为零。Host 在建好两个独立的初态 bank 后运行原有 forward，
验证通过才向消费者发布。接触观测与 reset 复用原有运行时和设备缓冲。

此入口要求版本 1 的 primitive frontend 合同及已核对的 TYX 配套。它在无 MuJoCo 环境中
使用现有 Host 与六个冻结 CUBIN。机器人支持范围见同页的 URDF 条目。Graph 及高级测量仍需单独验收。
原有 MuJoCo 编译入口继续使用自己的 CPU 参考输入及准入。

## 接触参考权重

导入 CPU 模型常数后，PhyCore 适配在创建原生 Host 前，按 TYX frontend
`set_const_0` 的退化分量规则准备设备端 `body_invweight0`。当可动 body
的平移和转动分量中一项小于 MuJoCo 的 `mjMINVAL`、另一项大于该值时，
沿用另一项作为接触约束的正则化权重。静态 body 和两项均为零的情况沿用
原值。该权重属于求解器派生量，不改变质量、惯量或接触几何。

仅检查一次同构模板，需调整时上传一次参考权重。两个原生状态 bank 共用
模型，无每环境派生副本，step、forward、reset 和 Graph 内无重算。配置
输入、CPU 模型、执行器阻尼及其他派生常数沿用原契约。

## Capacity metadata v1

`PhyCoreRuntime.capacity_info_contract_version=1` 与 `capacity_info()` 返回双 bank
已分配 Contact/Constraint 数组的逐字段可访问字节数、实际 nworld/naconmax/njmax
和部分缓冲总和。包括 packed component 与原生 padding，不再次乘 world 数。
这是独立持有的冷 metadata，无设备读回、等待、设备分配或物理推进；不含 model、
Host 工作区、观测/备份、allocator 开销及 Graph，不是总显存或未来容量保证。
预算阈值和用户预警属于接口层；运行时不因预算改变实际分配。其余资格限制见下文。

早期 B 系列验收、旧依赖和 Panda、FANUC 的历史数值对照见[原始记录](../archive/reports/phycore-early-qualification.md)。

## 所有权与失败

每个实例独占模型、两个持久 data bank、两个 Host handle 和一条 TYX CUDA stream。
每次 step/forward/reset 从已发布 bank 复制积分状态到候选 bank，验证完成才发布。
只复制 time、qpos/qvel、act、warmstart、控制/外力、equality 和 mocap 积分字段；
派生量由 Host 计算。循环遍历固定字段，不逐 world 调度。
模型只在准备时转换；CPU MuJoCo forward 仅用于初始 data 准备。

当前 API 是同步 direct 验证接口：有明确的 stream completion、容量和有限值 host 检查，
快照包含 D2H，host 控制写入包含 H2D；reset 使用持久 device selector 和完整积分备份，
完整初态和未选观测限制见[原生装配](../architecture/native-assembly.md)。
复制工作随 N×状态宽度增长。这些成本公开保留，不能作为 P2PE 高频 executor 或性能结果。
后续应与 P2PE execution epoch gate 和 device 检查接合，避免第二套事务与同步。
关闭失败保留未释放资源可重试；进入关闭状态后拒绝再次推进。

当前限定 Euler、Newton 约束算法、dense Jacobian、同构 world；不接受插件、flex、
userdata 或原生 sensor。`graph_conditional=True` 选择内部约束循环：未处于捕获时，
Host 读取 device 条件并同步 stream 后继续循环；实际捕获时才登记条件 Graph。
因此此 direct 验证入口不能称为已经执行或资格化整步 CUDA Graph。
外部 stream、异步/D2D 接口、任意状态写入、传感器、整步 Graph 与 P2PE C ABI 尚未接入。
`require_asset=False` 保留完整原生碰撞/接触数据，不意味着 resident articulation lowering
已支持所有 geom、equality 或 actuator。

## B3b：公开存储与候选执行

接口和职责以[引擎集成合同](../architecture/engine-integration.md#字段借用与候选执行-v1)
为准。本批只改 PHYMEO 的适配和公共借用描述，原生 Host、TYX 和六个 CUBIN 不变。
同步 step/forward/reset 保持入口，改为复用候选事务；不改生产排序和数值容差。

既有 env-b1j 从工作分支源码运行，进程同时检查三包未安装并禁止三包导入；不声称
已更新安装 wheel。`test_phycore_execution.py` 的 13 项真实 CUDA 测试覆盖 N=1/8/64、
四子步统一发布、借用权限/stale、丢弃、异常锁存及准备/清理失败恢复；与既有 masked
观测、工作区测试合计 28 通过。9 项历史 installed B1c 对照因未配置参考而跳过，
不记为通过，没有为此新建环境或复制历史大制品。证据见实验根 `evidence/b3b-*`。
原同步入口定向回归另有 11 项通过：落体/forward/reset、命令力原子性、接触响应、
清理重试、驱动控制和双实例隔离。没有重跑机器人严格跨实现数值调查。

执行结构中 begin 只复制一次 integration 字段；计数实测四子步完成仅校验读回 4 字节；
局部 reset 的 forward 与未选观测保持共用一次完成读回。测试禁止准备后调用数组
工厂，禁止新执行路径 `.numpy()` 全量校验；不把这些计数写作完整 CUDA 分配或性能资格。
原生 direct 内部条件同步、CPU 冷初始化和显式 host snapshot 成本仍存在。

独立代理两轮只读复审，已修复准备失败 pending 残留及校验预热失败 owner 保留，
没有剩余阻断。审查者未运行 GPU。Ruff 与 diff 检查通过；全仓文档仍有 479 条历史
缺失目标，日志与 B0 相同；公开 TYX 导入检查仍拒绝已有 mujoco_task_workspace.py
的 tyx.torch 导入，本批未修改该模块，不借机扩展整理范围。

该节点没有授予 P2PE 物理 C ABI、resident、Graph、外部 stream、传感器、安装或 GUI
资格。后续先接公开字段转换、candidate owner 与错误门禁，再完成实际 C ABI 数据闭环。

## B3f：端点 body 观测

公开合同与派生资源成本见[集成合同](../architecture/engine-integration.md#步后-body-观测-v1)。
只复用已有 TYX 运动学计算，不修改 Host、求解 CUBIN、排序或既有物理容差。
原生执行套件 20 项通过：原 13 项保持，新增自由落体 N=1/8/64、偏心 COM 速度、
多 branch/固定子 body、NaN/执行失败不发布与 discard 恢复、prepare/close 双失败
owner 保留。四子步只增加一次端点运动学；forward/reset 不重复 FK，命令不做 FK。
对应 P2PE 实际 DLL 资格单独记录于其 `docs/phymeo-cabi.md`，跨仓完整来源、提交和
哈希见实验根 `evidence/b3f-summary.json`。复用 env-b1j 源码入口，不声称安装升级。
全仓文档检查仍有历史缺失目标，日志与 B3b 的 SHA256 相同；本批不扩展无关修复。

## B3g：接触测量与受控发布

新增可选接触观测合同 v1，见[公共合同](../architecture/engine-integration.md#接触测量-v1)。
它复用锁定 phycore_tyx.contact_force，保持求解 Host/六 CUBIN、生产排序和现有容差。
设备端提取最后子步测量，命令不重新求解，masked reset 合并未选旧记录；错误归入
现有固定完成 gate。具体采样时刻按 world 保持，不与 body 积分端点混淆。
首轮专项 4 项通过，后续增加有效 EFC 行、空接触/stale、联合容量与多接触记录测试，
并由独立代理复审；逐项结果与配套实际 DLL 验证在实验根 `evidence/b3g-summary.json`。
继续复用 env-b1j 源码验证，不宣称 wheel 安装或 Graph/传感器资格；旧数值失败保留。

实际执行套件先有 26 项通过；审查收尾修正采样捕获/初始化 owner 后，接触专项
8 项全部通过（含新增 6D 斜面 wrench 转换/摩擦方向及 prepare/close 双失败），
其余 20 项未重复运行。全仓文档仍有 479 条历史缺失链接，日志散列与 B3f 完全相同。

## B3i：候选设备观测

公开 observation_bank 与只读 execution_error 合同支持 P2PE 在物理完成前排入
受门禁保护的设备 gather；语义见[候选设备观测](../architecture/engine-integration.md#候选设备观测执行-v1)。
只调整 PHYMEO 公开借用边界，求解 Host、六 CUBIN、TYX、生产排序和容差均不变。
实际 CUDA 定向测试 4 项通过：N=1/8/64 的 bank/权限/stale/延迟发布，以及错误
锁存、discard 清 gate 和恢复；日志为配套实验根 evidence/b3i-native.log。
继续复用 env-b1j 源码验证，不声明独立安装、Graph 或 GUI 已通过。

## B3j：设备选择更新

enqueue_update 可借用 bool[nworld] 设备 mask，执行一次 forward 后保留未选
世界的旧派生观测和接触记录。调用方仍负责正确选择写入；公共合同见
[选择世界更新](../architecture/engine-integration.md#选择世界更新-v1)。
原生 CUDA 9 项通过，包含 N=1/8/64 的选中 q 修改、未选 q/v/力/body/接触采样保持，
以及既有延迟发布、reset 和紧凑校验回归。接触按 world 身份比较，不把 GPU 行顺序
作为身份；不改生产排序或容差。首轮测试误用 step 参数已修正，原始日志保留。
Host、TYX、六 CUBIN 不变；没有新环境/SDK 副本，证据为配套 evidence/b3j-native-final.log。

## B3l：设备 reset

新增公开设备 mask 入口，保留到事务结束；不经 NumPy 或 host 转换。复用已有原生
reset/forward 和未选观测保持，没有修改 Host 或六 CUBIN。合同见
[设备 reset v1](../architecture/engine-integration.md#设备-reset-v1)。
原生 CUDA 9 项通过，覆盖 N=1/8/64 全选/空选/局部 reset、接触及力/body 保持，
并回归 selected update 和 host masked reset。热阶段禁止 host assign、numpy 和
tx.empty；记录为配套实验根 evidence/b3l-native.log。实际 C ABI 由 P2PE 配套验证，
不以本测试替代 Graph、安装、GUI 或完整发行资格。

## B3m：自由根写入前置合同

FREE 根的公共世界 origin pose / COM twist 通过 prepared native binding 转换为
PhyCore qpos/qvel。一次冷准备、一次候选更新与原生 forward；不改变 CUBIN。
具体字段、四元数检查、保留分量和成本以
[FREE body update v1](../architecture/engine-integration.md#free-body-update-v1) 为准。

正式入口仍在 test_phycore_execution.py：12 项 CUDA 选择集通过，其中新增
6 项覆盖 N=1/8/64、两个非零 COM 自由体及受约束 child、分量保持、step/reset、
非法输入原子拒绝/丢弃恢复、空绑定及准备/关闭失败保活；另六项回归设备 reset
和 selected update。增强选择测试三项通过，未选 body/未写分量含 NaN 不被消费；
补充一项负例通过，有限 twist 经 COM 转换溢出、真实 native storage/input alias
在修改候选前拒绝。CPU MuJoCo 矩阵和 mj_objectVelocity 仅作隔离测试参考。
当前 kernel 容差在首次比较前固定，未因候选失败改变。
最终 N=1/8/64 再验三项通过，execution_costs 的新增准备缓冲容量分别为
147/896/6888 字节（两个 FREE body）；此数不是整个 runtime 峰值显存或吞吐。

首次三失败均发生于测试末尾误用同步 step 的 steps 参数，改为既有
begin/enqueue_step(steps=4)/complete/accept；前面的坐标/速度检查已通过，原日志保留。
独立只读复审无剩余生产阻断。未执行完整库、Graph、P2PE body C ABI 或 GUI；
证据为配套实验根 evidence/b3m-{free-final,free-selected,free-negative}.log。

## B3o：逐 body 组件与输入错误分类

新增 free_body_component v1，保持原 free_body_update v1 调用可用；各 body 可用
不同组件，额外 selected worlds 与 body mask 合并，使混合字段只执行一次 forward。
PhyCoreInputError 仅表示独立输入转换失败，未发布候选可丢弃；其他错误仍保留
执行失败分类。公开语义集中在[FREE body update](../architecture/engine-integration.md#free-body-update-v1)。
原生 CUDA free-body 9 项通过，含 N=1/8/64 逐 body 组件、非法 flags/原子恢复、
非零 COM、未选分量保持及既有负例。Host、TYX、六 CUBIN 与容差不变；没有新增
原生工作区容量，未扩充排序或微小数值诊断。配套证据为 evidence/b3o-native.log；
实际 DLL 由 P2PE 另行验证，不表示独立安装、Graph 或 GUI 资格。

## B4b：外部 stream 原生绑定

stream binding v1 的定义见[集成合同](../architecture/engine-integration.md#stream-binding-v1)。
实际无 Newton/Warp/MuJoCo-Warp 进程 7 项通过，含 N=1/8/64 控制/step/forward/
masked reset、旧/候选真实 CUDA 捕获拒绝、双 bank 第二次准备失败恢复、退休失败、
回滚失败与 close 重试。另三规模原生计数复测通过；每次实际换流固定两个 bank
rebind，同指针不增加。原生 Host 与六 CUBIN 不变，不追加物理排序或数值差异调查。
TYX 新增 validate_context，实际候选测试使用隔离仓源码，未改旧安装环境；
现有 direct 条件读回同步保持。证据：配套根 evidence/b4b-native-{final,counters}.log。
完整库、Graph 推进、安装和 GUI 不由本批继承资格。

## B5a：固定四子步 Graph

step_graph v1 定义见[固定 Graph 合同](../architecture/engine-integration.md#fixed-step-graph-v1)。
仅改 PHYMEO 运行组织，复用 TYX native stream capture 与既有 Host，六 CUBIN 不变。
主案例 4×10 ms；两 bank 原生捕获不推进，无预热 rollout 或全状态恢复副本。
正式测试 test_phycore_graph 验证简单控制/接触 N=1/8/64、body/contact 观测、
局部 reset、GC、换流、捕获失败、关闭重试、错误不发布和显存采样。

初轮综合运行 9 通过、2 失败：直接注入 raw NaN 超出借用输入的有限值前提，
触发 CUDA 719 并连带阻断后续采样；保留 evidence/b5a-native-final.log，不宣称
原生 CUBIN 已修复或支持此恢复。改用紧凑错误位故障注入验证发布门禁，并由
P2PE 正式输入测试验证 NaN 拒绝。两项后续均通过，见 b5a-native-gates-memory.log。
8 次交替流捕获/重放的 free memory 均为 7240417280 字节（共享 GPU 观测）；
此规模未观察到持续增长，不等同长期/机器人峰值显存或完整 Graph 资格。

## B6a：接触参考点前置合同

为附着体 COM 力矩提供与接触力同一求解时刻的公共借用位置；合同和成本集中在
[Contact reference v1](../architecture/engine-integration.md#contact-reference-v1)。
不混用步后姿态，不增加 forward，也不修改 TYX/codedev/Host/六 CUBIN。
正式入口为 test_phycore_execution 的 contact_reference 两项（含三规模参数化）：
偏心 COM 的 CPU 几何参照、direct/Graph 四步、命令保持、masked reset、非有限
派生输出拒绝与 discard 恢复。CPU 只执行 mj_kinematics，不作跨求解器轨迹验收。
新几何比较容差固定 1e-6 m，时间 1e-7 s，不改变已有测试容差。
最终执行结果与审查统一保存配套实验根 evidence/b6a-summary.json；SensorView
筛选、聚合、采样和安装 GUI 并未因本合同而完成。

## B6c：求解时刻 body 测量前置接口

公共字段、所有权、成本和可用范围集中于
[Solve-time body measurements v1](../architecture/engine-integration.md#solve-time-body-measurements-v1)。
配套 codedev a7 源码提供预分配 RNE 调用层，复用锁定算子；六 CUBIN 与 Host 不变。
不新增求解算法、不做跨求解器排序/微小数值差异调查。默认不开启测量时成本不变。

正式 pytest 入口 `tests/test_phycore_measurements.py` 最终 10 项通过（70.96 s），
覆盖 N=1/8/64 解析铰链与自由落体、direct/固定四步 Graph、求解时间、局部 reset、
command 保持、非有限观测拒绝和恢复、外部 stream/GC/换流、准备与清理失败保活。
保持现有容差；独立解析参照使用既定 1e-6，时刻 1e-7 s。保留 TYX AST 弃用告警。
初次最终入口遗漏 `phymeo/` 路径而未收集用例，修正入口后上述全套通过，原日志保留。

本批是配套源码验证，未覆盖旧环境中的已安装 a6；不在原环境安装替换。
独立复审关闭 current-device/冻结布局门禁发现；未运行新 GUI、完整 release 或性能。
接触支撑/非零外力矩、site frame 和 P2PE IMU/F-T SensorView 属于后续接入验收，
不能据本批 body 测量测试宣称完整 F/T 能力。证据见配套根 `evidence/b6c-*`。

## B6d：公开 site 投影与消费方 IMU/F-T

本批补充 [Selected body-site projection v1](../architecture/engine-integration.md#selected-body-site-projection-v1)，
通过公开 BodySite、编译绑定和预分配投影让消费者借用求解时刻测量。
不重建 Newton 模型，不插入 native sensor，不增加物理推进、forward 或 RNE。
codedev/TYX、六 CUBIN 与 Host 均不修改。

正式 `tests/test_phycore_sites.py` 最终 6 项通过（39.01 s）：N=1/8/64 的偏心
旋转 site、非零外加力矩、Graph 四子步、局部 reset、command-only 保持、
接触支撑比力和自由根 reaction、来源失配、准备/清理失败保活。
热投影禁止 tx.empty/Array.numpy 的检查通过。接触参照是同次物理测量的受力平衡，
未追加官方 MuJoCo-Warp 对照或轨迹排序调查。

新增测试首轮遗漏 site 参考点变换中的动态力矩项、误把 contact_world 的
`[capacity,1]` 当作一维；修正解析公式和索引后通过，无生产算法或容差修改。
更早的投影 device 字符串检查已修复，原始失败日志全部保留。
既有 TYX AST 弃用警告保留。消费者 P2PE 的实际 DLL/host/D2D、错误与生命周期
验证在其 `docs/phymeo-sensors.md` 记录，不能替代独立安装、GUI 或完整传感器资格。
来源、载荷、最终提交及审查见配套实验根 `evidence/b6d-summary.json`。

## B6e：预准备设备射线前置接口（部分验证）

公开几何、编译绑定、借用与成本见
[Prepared selected ray queries v1](../architecture/engine-integration.md#prepared-selected-ray-queries-v1)。
复用已有解析求交与 TYX Mesh/BVH；没有新物理推进、forward、逐帧几何上传或快照。
TYX 冷构造先注册嵌套资源 owner 再提交异步工作，异常后由 runtime 保留并重试关闭。

原射线路径 21 项通过（14.19 s），新增 test_phycore_rays 9 通过、1 失败
（271.44 s）；N=1/8/64、解析几何、FANUC mesh、固定 bank Graph、错误门禁和
嵌套失败保活通过。Panda 原始命中 shape ID 与 CPU mj_ray 不同，未确认原因，
保留原断言及失败，不授予其完整射线资格，也不归因为求解器缺陷。标准对象分配
调整后嵌套构造/关闭 2 项复测通过（18.86 s）。TYX 配套 71 项回归通过（16.92 s）。

独立复审明确 Graph 只捕获固定 bank；bank 发布切换后须由消费方选对应 Graph
或重新捕获。当前逐 ray 遍历形状，mesh 内部用 BVH，不声称场景级加速结构。
原生测试不是 Camera/LiDAR C ABI、安装或 GUI 验收。文档检查 479 个既有缺失目标
未变；公共导入检查的 mujoco_task_workspace 既有违规未变；既有 AST 弃用告警保留。
不改六 CUBIN、Host、现有容差或生产排序；不开展跨求解器微差调查。
证据、来源与提交统一记录配套实验根 `evidence/b6e-summary.json`。

## B6f：持久射线容量与消费方接入

prepared_ray_capacity_rows 明示 sample 可使用容量首维大于 selected rows 的输入；
仅计算选中前缀，输出仍是 compact row/ray 顺序。消费者可复用持久 buffer，不需
在热路径重建 view；max_rays 与 int32 容量门禁保持。N=1/8/64 的正式原生 endpoint、
step/reset 测试改用完整容量输入，3 项通过（26.60 s）。旧的精确 rows 输入仍兼容。

P2PE 用一个最大容量 query 为所有 Camera/LiDAR batch 顺序 sample→gather，避免
复制几何/BVH；PHYMEO 仍拥有 query 生命周期，P2PE 只拥有挂载和字段转换 scratch。
本批不改求解器、六 CUBIN、Host 或容差；Panda 原始 ray ID 对照失败仍保留。
配套 C ABI 结果及最终来源统一见实验根 `evidence/b6f-summary.json`，不替代安装资格。

## B6h：公共 visual 快照

新增独立冷显示快照，来源/尺寸/所有权见
[Cold visual scene v1](../architecture/engine-integration.md#cold-visual-scene-v1)。
原生编译与 visual 合同 29 项通过，含真实 Panda/FANUC 所有原生 ndarray 不变、
多形状、相对 mesh、源文件移除、旋转有限平面、UV 独立索引及纹理显式拒绝。
Panda 本夹具无 visual，明确发布 collision_geometry fallback；FANUC 保留真实 visual。
未变更求解器、六 CUBIN、Host、容差或生产排序。初轮测试路径及断言错误保留。
消费方实际 DLL 结果及各仓提交统一见配套实验根 `evidence/b6h-summary.json`；
这些源码验证不代表完整纹理、resident、安装或真实 GUI 资格。

## Body external wrench v1

PhyCoreRuntime.body_wrench_contract_version=1。RuntimeStorage 的 xfrc_applied 是已有
双 bank 原生命令 owner 的可借用 float32[N,native_body,6]，世界坐标、body COM 参考点，
前三项 force(N)、后三项 torque(N·m)。仅 prepared candidate 可写；输入须有限且
满足公共字段前置条件。begin/candidate、discard、masked reset 沿用原 INTEGRATION_FIELDS，
不建立另一套物理命令镜像。它不是接触或关节反力测量。

构造参数 body_wrench_lifetime 冻结为 persistent（默认，保持既有行为）或 one_substep。
forward 不消费；one_substep 只用于下一次物理推进的第一个子步，RNE/IMU 消费对应
求解时刻输入后清零，后续子步使用零外力；一次推进只额外清零一次，无额外同步。
固定 Graph 捕获同一行为，无 direct fallback。清零只影响未发布候选，失败仍可丢弃。
跨框架命令寿命的名称转换由消费者负责，PHYMEO 不依赖 P2PE schema。

正式 tests/test_phycore_execution.py 登记 N=1/8/64 direct/Graph、独立球体 F/m 与
T/I 参照、forward/局部 reset/discard 和测量时刻用例。六 CUBIN、Host、原容差和排序
保持；没有开展 GPU 微差对照，实验记录见配套根 evidence/b8j-*。

## Shared scalar drive parameters v1

`scalar_drive_parameter_contract_version=1` 提供 `scalar_drive_parameters()` 冷
host 元数据及 `update_scalar_drive_parameters({name: {kp, kd, effort_limit}})`。
仅限 managed independent scalar actuator；参数全 world 共享，单位遵循原关节
SI/PD 合同，零限额为不限幅，不修改 qfrc_applied。目标、reset 初始命令及拓扑
不变。自主标量 URDF 通过 `supports_scalar_armature_updates` 声明同批
`armature` 更新，MuJoCo 编译模型继续使用原 PD 合同。摩擦、per-world 参数和
控制模式转换仍在该接口范围外。

Runtime 在 idle、非 capture 状态全量预检，原位上传 bias/force range/系数，
用 TYX 检查当前与 reset 目标组合不会生成非有限 ctrl，再执行一次候选 forward
并接受；错误恢复设备参数、系数和 validation gate，恢复失败保留 owner 并进入
close-only。host model 元数据仅成功后更新。固定 Graph 继续借用同一组指针。
增益修改后 reset 从原始目标与当前系数重算 ctrl，精确保留未选世界的 ctrl。

自主标量 armature 用编译时的零关节参考位姿生成同一惯量矩阵和雅可比，
在一个本地模型事务中更新 `dof_armature`、`body_invweight0`、
`dof_invweight0`、`actuator_acc0` 与 `stat.meaninertia`。对浮根整体保留六个
自由根列及固定连杆的惯量贡献。独立刚体的逆惯量权重保留，平均值计入其惯量。
预检拒绝非有限、负值和不可表示的参考求解器尺度。成功后生效元数据公布，
reset 按原始状态和当前模型 forward。无需替换模型、数组地址或重新捕获 Graph。
计算仅在 armature 实际变化时执行，冷 CPU 求解为 O(D³)，随模型而非 world 数增长。

冷成本 O(actuator) 参数 journal 与上传，O(world×control) device 预检，新加
一次4字节显式读回；成功更新/失败回滚的参数上传字节和次数可由 execution_costs
查询。无新持久 device buffer、逐 world Python 调用或 step 开销；改增益后的
reset 增加两次 device launch。正式 tests/test_phycore_runtime.py 覆盖 direct/
Graph N=1/8/64、实际 actuator 输出、原位 Graph、局部 reset、失败回滚、捕获拒绝
及当前/reset 目标溢出阻止 forward；结果见配套根 evidence/b8p-*。

本批7项实际GPU测试通过（44.28s），来源目录与装配56项通过（1.13s）。
独立只读复审后补齐捕获拒绝、派生ctrl预检及失败gate清除；消费方另验证
Stage回滚及立即host/D2D读取，不以snapshot替代正式字段执行门禁。
六CUBIN及Host散列相同。既有TYX AST弃用警告保留；未修改求解器数值容差或排序。

## Staged updates v1

`staged_update_contract_version=1` 在同一 prepared ticket 内允许多次
`enqueue_update`、`enqueue_free_body_update`、`enqueue_reset`，显式传入
`defer_refresh=True`。写入、自由根转换和 reset 按 canonical stream 顺序立即执行；
仅控制合成、forward 和派生观测推迟。调用方复用输入 buffer 时须在同一 stream
上排序。Runtime 保留借用数组引用至 ticket 结束，不接管 caller buffer 所有权。

`flush_updates(ticket)` 刷新一次观测但不等待/发布；`complete_execution` 自动
flush。`enqueue_step`/`enqueue_forward` 直接消费 prepared 编辑，step 不额外
forward。materialized/enqueued 后的命令续写见下节；状态/reset 仍要求先完成。
只有状态/reset 涉及的 world 加入刷新 mask，command-only world 保留求解时刻观测。
reset 仍恢复原初态和控制，之后同 ticket 的写入按顺序覆盖，不重新复制接受 bank。

非有限派生 ctrl 设置输入错误且保留原有限 ctrl；候选不得发布。纯 free-body 和
scalar-control 输入错误（包括组合）可 discard 后恢复，其他原生错误保持 fatal。
新增一个 Runtime-owned bool[N] mask；每批清零一次，每个状态编辑做一次 mask union，
无新增物理状态副本、host 快照或隐式同步。execution_costs 分列批次、编辑、刷新次数
与 mask 字节；borrowed_inputs 保留本 ticket 的不同对象，空间随实际借用对象数增长。

正式测试在 `tests/test_phycore_runtime.py`；配套实际 C ABI 测试与记录见实验根
`evidence/b8q-*`。六 CUBIN、原生 Host、TYX/codedev 与既有数值容差保持不变。

## Command continuation v1

`command_continuation_contract_version=1` 提供 `prepare_command_update(ticket)`，
把已有 prepared/enqueued ticket 置为可写命令阶段；只能写控制目标、广义力和
body外力，不能通过借用数组写物理状态。`state_editable` 明示是否仍能写状态/reset。
已刷新/推进后的状态/reset 在任何转换、restore 或 forward 前拒绝；后续完整支持
需要保护当前候选未选世界观测，不能用原 accepted bank 代替。

同一 ticket 可重复 enqueue_step，使用同一 bank/canonical stream，最终一次
complete/accept 或 discard。错误标志持续累积；中途不清零、不复制 rollback
baseline、不新增 forward/同步或设备 buffer。command-only flush 保留候选已有
的 endpoint、solve-time 接触/测量及时刻，不能重新复制旧 accepted 观测。
设备观测读取仍为 provisional；调用者仅在最终完成成功后将其视作有效发布，
发生任何完成错误须丢弃本 ticket 结果。允许同stream read→command→read排序。

原生与实际 C ABI 测试分别在既有 runtime/cabi 文件登记：四次命令/子步一次完成、
direct/固定Graph、N=1/8/64、观测保持、晚期输入错误、状态拒绝后继续及释放。
没有新增持久内存或规模相关host循环；原生direct Host内部条件循环的同步成本仍在。
证据见配套实验根 `evidence/b8r-*`，不授予全部交错状态/reset或完整GUI资格。

B8r 原生continuation/staged共13项通过（79.63s），one-substep外力、延迟发布及
foreign ticket/失败恢复6项通过（37.02s）。对照为同一实现不同完成边界，容差
沿用1e-6；不是跨solver数值专项。独立只读复审无生产阻断。PHYMEO文档479项
历史缺失链接及日志SHA保持，仍失败；消费方安装/GUI结果由配套记录单独发布。

## 自主编译圆柱

free-body、静态场景和标量 URDF 通过 frontend 的 `CYLINDER_INPUT_CONTRACT=1`
提交局部 Z 轴的原生圆柱。尺寸依次为半径、半高。URDF 保留碰撞位姿及来源
连杆，显式惯量继续按原模型读取。自由刚体以及固定树的缺省惯量按均匀实体推导。

## 无 MuJoCo 的自主 URDF 资源与被动关节

标量编译器在自身持有的 XML 树读取有限的 compiler 配置，保持原文件和来源散列。
视觉网格与碰撞网格使用同一套 STL、OBJ、MSH 几何解码，保留比例、连杆局部姿态和 URDF 材质颜色。
`strippath="true"` 先取引用的文件名，再在指定的本地目录查找。例如
`package://robot/meshes/link.obj` 会按 `link.obj` 查找，此操作不需要 ROS 包索引。
`discardvisual=true` 跳过视觉网格加载。碰撞仅从 collision 定义生成。
浮动标量关节的被动项按源关节名收集，再按编译 DOF 次序写入。缺省值与现有
空声明保持一致。显式关节属性和候选模型的全局参数覆盖优先。

自主胶囊和椭球使用 frontend a19 的形状输入合同。胶囊按圆柱和两半球组合
计算惯量，椭球按三半轴计算惯量，沿用均匀密度和显式质量优先。

## 浮动底座保留固定连杆

自主编译为每个源连杆保留 body 与碰撞、视觉和惯量引用。
带固定连杆的浮动树与现有固定底座编译共用全连杆表。
自由根的线速度采用世界根原点速度，角速度采用根局部轴。参考质量矩阵使用
各原始连杆的 COM 雅可比和原惯量计算。由模型拓扑生成的焊接关系供原生前端绑定。
固定连杆不占用 q 或 DOF，仍发布各自的关节 frame。

### 浮动底座十子步固定 Graph

显式设置 `joint_velocity_limit_scale` 的 PHYMEO 自主标量树可复用 URDF
速度上限，在设备端对初态和每个子步的速度执行同一上限检查。失败进入
现有 candidate 完成检查并阻止本批发布。十子步 Graph 仅准入
`implicitfast`、2 ms 的浮动分支树，绑定两份既有 bank，并要求启用上述检查。
四子步及默认 direct 的配置规则保持。

同类自主浮动分支 URDF 在 2 ms implicitfast 下也可捕获固定单步。
控制器可在每次重放前使用上一步的关节状态重新计算力矩。单步沿用设备校验、
候选发布及双 bank 资源生命周期；十步重放仍要求速度保护。

固定单步模式还为两个候选 bank 各捕获一份命令写入时使用的 Graph，重放上次求解观测的
复制和设备校验。每次写入仍在绑定流完成校验后发布，失败可丢弃候选。状态刷新或同一
事务中已准备好观测时，继续走对应的原路径。`command_check_replays_current_capture`
统计当前这组 Graph 的命令校验重放次数，物理步计数沿用 `step_graph_replays`。

自主标量编译接受 URDF `continuous`。选用支持
`CONTINUOUS_INPUT_CONTRACT=1` 的 frontend 时，编译为无位置限位的 hinge，
保留可选的 effort、velocity 额定值及被动阻尼、摩擦。浮动底座使用带完整连杆表的
STL 碰撞路径，原 collision 的位姿、尺度和归属保留。不同连杆有同名 collision 时
以连杆名区分。原 STL 三角数据用于资产绑定，碰撞走现有 PhyCore 凸体路径。


### 有限静态三角面与刚体焊接

有限三角面描述由 frontend 在模型准备时上传，两个数据 bank 分别预绑定接触
输出。CPU 和 CUDA direct 使用相同面域检测，并把当步接触合并到同一个约束输入。

自主自由刚体模板的 `NativeBodyWeld` 使用命名刚体或 world，目标默认取编译初态。
锚点属于 body2 局部坐标，旋转采用 XYZW。编译器冻结求解所需的两个局部锚点和
相对旋转，frontend 在两个 Data bank 初始化启用标志。低频读回从已发布 bank
取启用状态，约束参数来自共享 Model。
