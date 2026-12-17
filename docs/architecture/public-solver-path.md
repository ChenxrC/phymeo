# 公共模型与求解器接入

`phymeo.sim` 的同步 Python 接口由 PHYMEO 统一建模和步进，各求解器负责其支持的物理计算。本页描述当前主线。同步接口沿用 PR #9 引入的双缓冲与回执契约，P2PE 通过同一求解器实例执行批量步进。

独立的文件模型可以通过 `SolverExternal` 绑定。多个独立求解器通过 `SolverCoupled.from_solvers` 协调，保留各自的输入、状态与回执。参见[多个求解器如何交换数据](solver-exchange.md)。

```text
ModelBuilder ── finalize(device=...) ──► sim.Model
                                            ├─ model.state() × 2 → a、out
                                            ├─ model.control()   → control
                                            └─ SolverX(model)    → 已绑定的 solver

solver.step(a, out, control, contacts, dt=...) → StepReceipt
    ACCEPTED → a, out = out, a → 读取 a → 下一步
    REJECTED → 保留 a → 按原因调整控制或步长 → 重试
    PARTIAL / UNKNOWN → 停止整批交换 → 按逐世界进度和支持的恢复方式处理
```

[从驱动力矩到工具位姿的完整示例](../../examples/newton_style/solver_step.py) · [公共协议定义](../../src/phymeo/sim/_solver.py)

[实验性柔性体网格与 XPBD / VBD](elastic-mesh.md)

## 模型、求解和读回分别归谁

注册执行器后，按需要调用 `actuator.step(a, out, control, dt=h)`。机械系统使用自己的 `solver.step(a, out, control, dt=H)`。各驱动器可分别走零步、一步或多步，未更新的驱动器沿用最近一次已接受的端口出力，初值为零。最后一个驱动子步后可编辑 `control.joint_f` 和 `control.site_f`。详见[多速率示例](independent-stepping.md)和[驱动接口](actuation.md#分开调用驱动器与机械求解器)。

| 环节 | 维护者应放在这里的内容 |
| --- | --- |
| 建模与冻结 | `ModelBuilder` 登记资产、实例、初态、驱动、约束或接触对。`finalize` 确定设备、模型布局和句柄映射。上层通过模型查找关节、连杆等物理对象。 |
| 绑定模型 | `sim.solvers.SolverX(model, ...)` 核对支持的模型特征、世界数、设备和精度，将公共布局转换为执行所需的数据，分配工作区。模型或接触律超出支持范围时要明确报告。 |
| 推进和提交 | 调用方从同一模型分配独立的 `a` 和 `out`，准备控制输入。求解器负责内核调度、临时状态、数值验证和回执；调用方负责依据回执交换缓冲区。 |
| 观测 | 关节场景可从接受后的 `a` 读取 `joint_q`、`joint_qd`，通过 `sim.link_pose(model, a.snapshot(), tool)` 得到工具世界位姿。新的力、力矩或接触读回应说明单位、作用对象、坐标系、参考点及采样时刻。 |

同设备、同场景做跨求解器比较时，只冻结一次模型，复用同一控制对象，每个求解器单独创建初态和输出缓冲。换设备时用同一份建模定义重新 `finalize`。粒子模型分配粒子状态，机器人模型分配关节状态；二者共用步进规则，各自保留物理字段。[模型及缓冲区工厂](../../src/phymeo/sim/_model.py)

## 已接入这条路径的代表性实现

| 公共入口 | 已验证路径 | 能力边界 |
| --- | --- | --- |
| `SolverArticulation(model)` | 两关节机械臂 → HOST CPU / FP64 | 本页机械臂案例使用默认 `host_robot` 适配器，无接触动力学。 |
| `SolverXPBD(model)` 与 `SolverVBD(model)` 的网格路径 | 三角布面和四面体软体 → TYX CPU LLVM / CUDA FP32 | 共用[柔性体模型和接触接口](elastic-mesh.md)。独立网格支持多世界，和 PhyCore 双向耦合限单世界 direct。 |
| `SolverXPBD(model)` | 粒子、距离约束和粒子接触 → TYX CPU LLVM / CUDA，FP32；有界转动和移动关节 → TYX CPU LLVM / CUDA，FP64 | 当前关节路径支持单世界固定基座树和关节限位；质量矩阵与偏置力在主机组装，位移预测及限位投影走 TYX。 |
| `SolverImplicitMPM(model)`，注册名 `mpm_tyx` | 单世界粒子连续体 → MPM-TYX / CUDA FP32 | 稠密或固定网格、地面和逐粒子本构。同步入口发布位置与速度，材料历史留在设备。[示例与运行范围](../development/implicit-mpm-tyx.md) |
| `SolverPhyCore(model)` | URDF、MJCF、USD 的公共机械臂模型 → PHYMEO 多体模型准备 → 后端模型和初态。已验证的模型包括浮动基座 URDF、平面关节和 URDF mimic | CPU 使用 mujoco_tyx，CUDA 默认使用原生 PhyCore。对同一个 CUDA 模型传 `use_mujoco_tyx=True` 可切换到 TYX。两个 CUDA 后端均支持同构多世界和局部重置。各格式的物理读回、原始资产和阻塞位置见[兼容性矩阵](multibody-compatibility.md)。 |

PHYMEO 维护公共物理语义、多体模型准备、后端绑定和结果映射。TYX 提供编译、数组和设备执行；codedev 的原生载荷提供匹配的 Host 和 CUDA 内核。应用与 P2PE 等消费方应通过物理对象和公开读回取得结果。[多体编译器](../../src/phymeo/sim/_multibody_compiler.py) · [后端绑定](../../src/phymeo/backends/_phycore_owners.py) · [消费方集成边界](engine-integration.md)

## 复制机械臂场景并选择 CUDA 后端

`replicate` 接收单世界模板，返回新建的世界编号。首次向空的默认 builder 复制 1,024 份会得到世界 0 至 1023。资产和关节布局共用，每个世界有独立的控制、状态和时钟。

```python
from phymeo import sim

template = sim.ModelBuilder()
template.add_mjcf("arm.mjcf.xml", name="arm")
builder = sim.ModelBuilder()
builder.add_ground_plane()
builder.replicate(template, copy_count=1024)
model = builder.finalize(device="cuda:0")

arm = model.find_instance("arm", world=17)
control = model.control()
control.set_external_joint_effort(model.lookup(arm, "joint", "yaw"), 2.0)
with sim.solvers.SolverPhyCore(model, use_mujoco_tyx=False) as solver:
    a, out = model.state(), model.state()
    receipt = solver.step(a, out, control, dt=0.001)
    if receipt.status == sim.StepStatus.ACCEPTED:
        a, out = out, a
        a = solver.reset(worlds=[17])
```

原生 CUDA 可通过 `PHYMEO_PHYCORE_SOURCES` 指定载荷清单。将 `use_mujoco_tyx` 改为 `True` 就能用同一个模型运行 TYX CUDA。`reset` 返回可继续步进的状态，选中世界回到模型初态，其他世界保持最后接受的状态。控制由调用方持有，重置后继续生效。

`add_ground_plane(height=0.0)` 在世界坐标中声明水平碰撞面，高度单位为米。省略 `world` 时，这个高度适用于当前和后续创建的世界。指定 `world=key` 可为该世界设置自己的高度，复制时模板中显式声明的地面也随副本保留。粒子、刚体和关节场景共用这个入口。已有的 `default_ground=True` 仍表示在缺少地形时自动补上零高度地面。

### 1,024 个世界的验收

同一份两关节机械臂 `arm.mjcf.xml` 分两种姿态验收。每个算例只调用一次 `finalize(device="cuda:0")`，两个求解器共用该模型。下表是 Windows 上 RTX 5060 Laptop GPU 的实测结果。

| 读取量 | 原生 PhyCore CUDA | mujoco_tyx CUDA |
| --- | ---: | ---: |
| 工具球初始压入地面 1 mm，推进 1 ms 后有接触的世界数 | 1,024 / 1,024 | 1,024 / 1,024 |
| 每个世界的接触点数、工具球向上法向力 | 1 个，6.185909 N | 1 个，6.185910 N |
| 重置世界 1023 后再推进 1 ms，该世界的 yaw 角 | −7.398844 × 10⁻⁶ rad | −7.398843 × 10⁻⁶ rad |

分世界施力算例采用零重力，按世界编号循环施加 −2、0、+2 N·m，各组分别有 342、341、341 台机械臂。逐世界核对了 yaw 的转向和角速度，零力组保持初态。第 1 步后只重置世界 1023，其余 1,023 个世界的位置、速度和提交时间戳逐值保持。再推进一步，世界 1023 到达 1 ms，其余世界到达 2 ms。以同一模型连续步进的 TYX 轨迹按各自时刻比较，原生后端的最大 yaw 角误差为 1.82 × 10⁻¹² rad，最大 yaw 角速度误差为 1.40 × 10⁻⁹ rad/s。

粒子 XPBD 在 CPU LLVM 和 CUDA 上各通过 22 项回归，涵盖复制与按世界覆盖地面、接触冲量和摩擦、空间哈希以及拒步重试。[双后端机械臂验收](../../tests/sim_v1/test_replicated_phycore.py) · [粒子多世界回归](../../tests/sim_v1/test_xpbd_worlds.py)

在仓库根目录执行下列命令。第一条需要设置 `PHYMEO_PHYCORE_SOURCES` 指向匹配 GPU 的原生载荷清单。第二条将 `cpu_llvm` 换为 `cuda` 即可复跑 GPU 粒子用例。

```sh
python -m pytest --require-phycore-cuda --tyx-mode cuda tests/sim_v1/test_replicated_phycore.py
python -m pytest --require-tyx --tyx-mode cpu_llvm tests/sim_v1/test_solver_xpbd.py tests/sim_v1/test_xpbd_contacts.py tests/sim_v1/test_xpbd_worlds.py tests/sim_v1/test_xpbd_spatial_hash.py
```

## Python 与 P2PE 如何读取同一套关节

Python 脚本直接构建场景。Phyzoic 通过 P2PE 的 C ABI 编辑 Stage。P2PE 在提交或创建预览时，将文件、实例位姿、具名初态和驱动交给同一个 PHYMEO builder。三种格式都在 `finalize(device=...)` 冻结为公共模型。关节 Q/V 宽度、独立驱动、联动映射和限位由 `model.joint_descriptions()` 发布。

```mermaid
flowchart TD
  Python["Python 脚本"] --> B["PHYMEO ModelBuilder"]
  App["Phyzoic"] --> ABI["P2PE C ABI · 编辑 Stage"]
  ABI -->|commit 或编辑预览| B
  B --> U["add_urdf · 资源、联动与限位"]
  B --> M["add_mjcf · 关节树、约束与执行器"]
  B --> D["add_usd · OpenUSD 组合、单位和坐标轴"]
  U --> F["finalize · 编译物理布局"]
  M --> F
  D --> F
  F --> Model["sim.Model · 初态、关节、驱动和编译结果"]
  Model --> Solver["SolverPhyCore(model)"]
  Model --> FK["编辑预览 · model.kinematics(instance)"]
  Solver -->|构造时绑定一个后端| Owner["每个求解器实例的一份执行状态"]
  Owner -->|执行物理计算| TYX["mujoco_tyx · CPU / CUDA"]
  Owner -->|执行物理计算| Native["PhyCore 原生 CUDA · Host 与 CUBIN"]
  Solver -->|Python 取结果| Py["step(a, out) · 同步返回回执"]
  Solver -->|P2PE 取结果| Batch["batch_execution() · 排入子步，提交后读回"]
```

USD 先经 OpenUSD 组合，再按公共模型支持的物理特性导入。各格式、资产和后端的覆盖见[多体兼容性矩阵](multibody-compatibility.md)。

mimic 主、从关节各占一个位置和速度坐标。物理约束连接两者，从关节的驱动目标按已编译倍率和偏移映射到独立通道。URDF 平面关节的位置分量依次为平面内两段平移（m）和绕法向的角度（rad）。

Python 和 P2PE 都用 `SolverPhyCore(model)` 构造求解器。Stage 在 finalize 前复制同构世界并设置分世界重力。每个实例持有一份后端执行状态。同步调用 `step(a, out, ...)` 完成一步并返回回执。P2PE 在实例首次推进前取得 `batch_execution()`，可以排入多个子步，在 DLL 同步时提交候选并发布读数。每个实例只允许一个状态发布方，批量消费者使用结束后由求解器统一释放资源。

P2PE 的 CPU 配置默认选用 CG，显式约束算法优先。这项选择随 Stage 一起写入公共模型。把 DLL 使用的模型再交给 Python 求解器时，两边读取相同的约束算法。独立 Python 模型继续沿用自身编译配置。

两个 CUDA 后端都可在构造时选择 `SolverPhyCore(model, execution_mode="cuda_graph", ...)`。同步 Python 循环仍用 `step(a, out, ...)`，可以按步更新控制并查看回执。批量调用方用 `prepare_step_graph(steps=n)` 固定捕获的步数，在相同节拍下用 `execution_mode="cuda_graph"` 重放。默认的 `direct` 逐个提交内核，适用的 TYX 模型会复用工作区和已绑定的启动参数。比较性能时应注明是否逐步发布主机状态、是否包含 Graph 准备和是否在每步同步。

### 原生 CUDA 约束行排序

`SolverPhyCore(model)` 默认关闭约束排序，省去排序内核、对应的 Graph 节点和临时存储。
排查同一输入在独立求解器中的重放差异时，可以使用
`sim.solvers.SolverPhyCore(model, sort_constraints=True)`。该参数在构造时指定，
通过 `solver.sort_constraints` 查询。它不改变公共模型，direct 和 CUDA Graph 使用同一配置。
低层 `PhyCoreRuntime` 接受同名参数，可用 `configuration_info()["sort_constraints"]` 核对。

开启排序需要原生 PhyCore CUDA、schema 3 或 4 载荷、稠密雅可比和金字塔摩擦锥。
不支持的配置会报错，包括 CPU 和 CUDA 的 `mujoco_tyx`。该开关只稳定求解前的约束行，
不改变接触池的输出顺序，也不控制求解器内部浮点归约。即使在同一设备上也可能有
[迭代次数与反力差异](../../tests/numerical.md)。性能报告应同时注明后端、约束排序和执行模式。

CUDA direct 的启动参数预绑定取决于所安装的 TYX 能力和模型特征。参见下文的执行计划与[CPU 和 CUDA 步进复测](../benchmarks/phycore-plans-2026-12-12.md)。[早期 CUDA 性能对照](../benchmarks/solver-phycore-cuda-2026-12-11.md)保留了当时的版本与计时边界。

刚体推动颗粒时，由 [`sim.RigidMPMCoupling`](../development/implicit-mpm-tyx.md#刚体推动粒子) 组合刚体批量执行与驻留设备的隐式 MPM。Python 和 P2PE 共用同一个采样时钟、碰撞映射与提交逻辑。

可按名称调用 `sim.solvers.create_solver("mpm_tyx", model, **options)`。内置求解器名和构造器统一在 `sim.solvers.SOLVER_REGISTRY` 登记。

## 同步步进契约

`sim.Solver` 是结构化的 Python `Protocol`。新实现提供 `step(a, out, control, contacts=None, *, dt) -> StepReceipt` 即可参与同一循环；`dt` 以秒计。每种实现还要兑现以下运行语义。[协议](../../src/phymeo/sim/_solver.py) · [回执与逐世界进度](../../src/phymeo/sim/_receipt.py)

- **调用前**。检查输入与输出的布局、是否别名、控制映射、设备和接触来源。对不支持的外部 contacts 明确拒绝。前置参数错误可以抛出异常，应在写入或推进前发现。固定步长求解器须说明何时确定步长，以及不同步长请求如何处理。
- **`ACCEPTED`** 表示本次选定的所有世界完成请求的整步。`out` 可读并可作为下一步输入。同步接口返回时，后端应已完成保证这一语义所需的同步。
- **`REJECTED`** 表示已确认没有物理推进。保留最后接受的状态，候选结果不能当作下一状态。调用方可复用原缓冲区，按 `reason` 修改控制、求解预算或步长中该实现允许调整的项。
- **`PARTIAL` / `UNKNOWN`** 分别表示已有可确认的部分进展，或至少一个世界的推进程度无法确认。读取 `receipt.progress` 和 `receipt.reset_required`，按实现支持的重置或重建方式恢复。只有能证明未推进时，才允许把失败当作可直接重试的拒步。
- **资源与扩展能力**。工作区、设备流和私有缓存由绑定它们的求解器管理。有设备资源的实现应支持确定性释放，示例用 `with` 管理其生命周期。上下文管理、`close`、`reset`、局部世界重置、观测及设备异步接口按实现说明。`Stepper` 可用于需要候选验证或回退的底层路径；现有底层 `Stepper.step(model, state, inputs, dt)` 有独立契约，公共循环直接调用绑定后的 `solver.step`。[底层 Stepper](../../src/phymeo/runtime/stepper.py)

执行器及支持新声明的机械后端通过 [`Capabilities`](actuator-models.md#后端能力声明) 报告九项可选操作。调用者需要区分拒步重试、放弃未提交候选和恢复已接受的检查点。各封装层的支持范围见[回退能力对照表](independent-stepping.md#各层的回退能力)。

## 为 URDF 关节配置受限电机

`SolverPhyCore` 可在导入 URDF 时为独立标量关节添加电机。以下模型只有一个名为
`slide` 的滑动关节。关节名用于查询自由度，电机名用于查找批量执行器目录中的控制列。
滑动关节使用 N，转动或连续关节使用 N·m。

```python
from phymeo import sim

builder = sim.ModelBuilder(gravity=(0., 0., 0.))
motor = sim.JointMotorSpec("slide_motor", "slide", force_range=(-3., 3.))
arm = builder.add_urdf("probe.urdf", name="probe",
                       articulation=sim.ArticulationOptions(joint_motors=(motor,)))
model = builder.finalize(device="cpu")
joint = model.lookup(arm, "joint", "slide")
a, out, control = model.state(), model.state(), model.control()
control.set_joint_targets(arm, feedforward=[80.])
with sim.solvers.SolverPhyCore(model, use_mujoco_tyx=True) as solver:
    result = solver.step(a, out, control, dt=.001)
    if result.status != sim.StepStatus.ACCEPTED:
        raise RuntimeError(result.reason)
    a, out = out, a
    force = solver.observe_joint_effort(a, joint)
    print(force.drive, force.external)  # 3.0 0.0
```

每个目标关节只能绑定一台电机。声明电机后，该轴关闭默认 PD，保留原有的关节控制列。
`control_range` 可进一步限制命令，`force_range` 必填，两个范围都必须包含零。
独立外力由 `control.set_external_joint_effort` 写入，在电机限幅后叠加。
批量接口使用 `drive_layout.actuators` 的目录顺序，不能用自由度索引代替电机列号。
实现和回归见 [URDF 电机测试](../../tests/sim_v1/test_urdf_joint_motors.py)。

## 后续开发放在哪里

| 变更 | 实施方式 | 评审时验证什么 |
| --- | --- | --- |
| 优化现有求解器 | 在已有求解器内部替换候选对搜索、投影顺序、内核或工作区。 | 原公共示例原样运行；检查物理量、接触配对和提交时刻。性能改动在同场景、同设备与相同步长下比较。 |
| 为同一算法增加 CPU/GPU 或另一种执行后端 | 在模型绑定时选择执行实现，共用公共物理模型与接口。后端专用索引、设备缓冲、Host 和载荷清单由绑定维护。 | 换设备只改模型的 `device`；同设备换后端只改求解器配置。对照物理读数和回执。 |
| 接入新算法 | 在 `phymeo.sim.solvers` 提供 `SolverX(model)`，推荐沿用 `Solver` 前缀。在绑定处声明所需物理特征，直接复用现有模型布局与发布逻辑；新增物理量时先明确建模、控制、状态或观测的归属。 | 用一个最小独立 Python 算例覆盖建模到读回。若与现有求解器有共同能力，再把同一冻结模型对象交给两者，复用原步进循环。 |

接入代码从 [sim/solvers.py](../../src/phymeo/sim/solvers.py) 的公共导出开始。关节状态的模型校验、双缓冲发布和逐世界回执可复用 [FramePublisher](../../src/phymeo/sim/_publication.py)；粒子路径可参考 [SolverXPBD](../../src/phymeo/sim/_xpbd.py) 如何校验候选结果后再写入输出。涉及模型转换的改动优先复用已有编译器，后端本机数组和地址的转换放在对应绑定中。把用户可运行的算例和支持范围随实现一并更新，便于下一个求解器复用同一测试。

跨求解器的验收以可解释的物理参考和有单位的容差为准。例如两关节机械臂只给 yaw 施加 2 N·m，推进 1 ms，同时检查 yaw 和被惯性耦合带动的 slide、工具位置及姿态。针对支持的功能，再验证触限反力、接受后交换、拒步后从原状态重试；覆盖部分推进、未知结果或局部重置的实现，应分别验证其恢复边界。[公共契约测试](../../tests/sim_v1/test_solver_contract.py) · [机械臂解析参考与跨后端用例](../../tests/sim_v1/test_shared_joint_xpbd.py)

CUDA 开发机可以独立运行 XPBD 与 `mujoco_tyx` 双方对照。需要原生 PhyCore 时，集成机再对同一模型做三方验收，用 `--require-phycore-cuda` 将缺载荷作为配置错误处理。具体命令和载荷变量见[开发与集成验收](../development/interactive2-host-solvers.md)。已验证范围以对应测试为准；历史专项场景、异步接口和其他求解器各自的支持范围可查[场景迁移记录](../development/interactive2-validation.md)。

## 粒子 XPBD 批量执行

`SolverXPBD` 和 `SolverPhyCore` 共用 `sim.BatchExecution` 的排队、提交、丢弃、读回和重置接口。只有多体绑定提供驱动布局与逆动力学。可在打开设备前通过 `sim.BatchExecution.capabilities_for("cpu", solver="xpbd")` 查询粒子能力。沿用同步循环时，调用方仍持有输入和输出，只在 `StepReceipt` 接受后交换。以下示例使用另一个实例，由批量接口持有状态。

```python
from phymeo import sim

template = sim.ModelBuilder()
a = template.add_particle((0., 0., .05), inverse_mass=1., radius=.05)
b = template.add_particle((.25, 0., .05), inverse_mass=1., radius=.05)
template.add_distance_constraint(a, b, rest_length=.25)
builder = sim.ModelBuilder()
builder.add_ground_plane()
builder.replicate(template, copy_count=2)
model = builder.finalize(device="cpu")
with sim.solvers.SolverXPBD(model) as solver:
    batch = solver.batch_execution(timestep=.001)
    batch.enqueue_steps(4)
    try:
        batch.synchronize()
    except sim.BatchRejected:
        batch.discard_pending()
        raise
    positions = batch.read_field("particle_position", by_world=True)
    batch.reset([True, False])
```

首次绑定时给定固定步长。多次 enqueue 共用一个候选批次，所有世界的所有子步都成功才发布。拒步时先丢弃候选，再从上次接受的状态重试。执行结果未知时关闭并重建实例。读回只返回已接受的数据，`read_contacts()` 给出末步接触。默认按模型行序复制位置或速度，`by_world=True` 要求各世界粒子数相等，按 `model.world_keys` 的顺序返回三维数组。空闲时可用 `set_control(model.control())` 复制持续的力输入。局部重置只恢复所选世界的初态、清除对应输入与接触，并重置其步数。

当前批量接口覆盖粒子、距离约束及粒子与地面和粒子之间的接触。TYX CPU LLVM 和 CUDA 均支持 direct。世界依次求解，残差校验和已接受状态在主机上。批量提交提供统一的发布边界，不保证异步执行或内核融合。关节 XPBD 仍走同步入口。[批量回归](../../tests/sim_v1/test_xpbd_batch.py)

## 批量更新与逆动力学

同一实例只选一种发布方式。同步循环用 step 与 StepReceipt。批量调用方在第一次推进前取得 BatchExecution，使用求解器持有的状态和工作区，关闭顺序为查询、求解器。

```python
with sim.solvers.SolverPhyCore(model) as solver:
    batch = solver.batch_execution(contract_version=1)
    with batch.prepare_inverse_dynamics() as inverse:
        qdd = np.zeros((batch.nworld, inverse.width), dtype=np.float32)
        force = np.empty_like(qdd)
        try:
            batch.enqueue_steps(8)
            batch.synchronize()
        except Exception:
            batch.discard_pending()
            raise
        inverse.evaluate_into(qdd, force)
```

示例使用 NumPy 和已有的多体模型。默认列顺序为公共关节 DOF，指定 columns 时可重排，-1 表示补零。每棵被查询的树都必须提供完整 DOF。worlds 保持给定顺序，mask 按世界号升序压紧。主机查询只读已接受的状态。设备调用方应在绑定流上验证选择和缓冲区，再用 enqueue_selected_into 排入查询，并检查延迟错误。此路径允许读取同一流中候选状态，不提交也不推进。RNE 加转子惯量，排除被动、驱动、接触和约束力。暂不支持肌腱和非线性或非标量等式。

批量写入先 begin_edit()，通过 storage_binding() 仅借用 edit.bank 的可写字段，随后 edit.enqueue() 申明是否需要更新运动学或组合控制。仅 CUDA 的命令续写允许复用尚未发布的候选状态。synchronize() 成功后才能发布，discard_pending() 保留原状态。两者在没有候选时都返回 False。

drive_layout 持有名称、分量、目标投影及独立写地址。parameter_updates(..., propagate_mimic_gains=True) 仅传递 kp、kd 和 mode，显式从关节参数按字段优先。read_scalar_joint(name, world) 返回已提交的位移、速度、驱动命令和约束反力。

### CPU 与 CUDA 的步进计划

`mujoco_tyx` 可为 Euler、ImplicitFast 配合 Newton 或 CG 的刚体模型预绑定步进。每个状态缓冲区持有独立的工作区和启动序列。每步重新检测接触、生成约束行、初始化搜索和判断收敛。复用不改变步长、迭代上限或容差。局部 reset 可独立执行前向刷新。

| 执行方式 | 复用与更新 |
|---|---|
| CPU direct | Euler 预先录制有阻尼和无阻尼的积分操作。每步按已提交的参数选择，两个缓冲区均能看到更新。 |
| CUDA direct | 启动列表在每个缓冲区首次使用时建立，录制前分配积分工作区。流或求解标志变化时重新绑定。收敛条件由主机读取，预绑定不要求设备端条件对象。 |
| CUDA Graph | 独立捕获并回放指定子步数，保留读取设备阻尼系数的分支。捕获时不嵌套 direct 启动列表。 |

[CPU 适用条件](../../src/mujoco_tyx/_src/cpu_step_plan.py)和 [CUDA direct 适用条件](../../src/mujoco_tyx/_src/cuda_step_plan.py)分别判断。带几何的预绑定要求 NXN 宽相，排除 SDF 与刚体传动执行器。柔性体、肌腱、带激活状态的执行器、模型传感器、流体和回调等仍用通用路径。CUDA direct 还排除稀疏布局、等式和需要凸体窄相的配对等。原生 PhyCore CUDA 由配套 Host 管理执行资源。

[步进回归](../../tests/test_phycore_step_plans.py)在两个缓冲区预热后检查工作区、计划命中、Graph 回放次数、阻尼切换和局部 reset。[CPU 接触回归](../../tests/test_phycore_cpu_runtime.py)另将状态、接触载荷与迭代次数同通用路径对照。
