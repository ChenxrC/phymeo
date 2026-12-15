# 公共模型与求解器接入

`phymeo.sim` 的同步 Python 接口由 PHYMEO 统一建模和步进，各求解器负责其支持的物理计算。本页以面向 `codex/interactive2` 的 PR #9 为基线，约定后续开发和评审使用的公共路径。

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

## 模型、求解和读回分别归谁

执行器模型、传动和驱动状态的分工见[执行器与传动](actuation.md)。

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
| `SolverXPBD(model)` | 粒子、距离约束和粒子接触 → TYX CPU LLVM / CUDA，FP32；有界转动和移动关节 → TYX CPU LLVM / CUDA，FP64 | 当前关节路径支持单世界固定基座树和关节限位；质量矩阵与偏置力在主机组装，位移预测及限位投影走 TYX。 |
| `SolverImplicitMPM(model)`，注册名 `mpm_tyx` | 单世界粒子连续体 → MPM-TYX / CUDA FP32 | 稠密或固定网格、地面和逐粒子本构。同步入口发布位置与速度，材料历史留在设备。[示例与运行范围](../development/implicit-mpm-tyx.md) |
| `SolverPhyCore(model)` | 固定基座标量关节场景 → PHYMEO 的 `MultibodyModelCompiler` → 后端模型和初态 | CPU 默认 `mujoco_tyx`；CUDA 默认原生 PhyCore，需匹配的 codedev 载荷。对同一个 CUDA 模型传 `use_mujoco_tyx=True` 切换到 TYX。原生绑定目前为单世界，TYX 支持同构批次。 |

PHYMEO 维护公共物理语义、多体模型准备、后端绑定和结果映射。TYX 提供编译、数组和设备执行；codedev 的原生载荷提供匹配的 Host 和 CUDA 内核。应用与 P2PE 等消费方应通过物理对象和公开读回取得结果。[多体编译器](../../src/phymeo/sim/_multibody_compiler.py) · [后端绑定](../../src/phymeo/backends/_phycore_owners.py) · [消费方集成边界](engine-integration.md)

可按名称调用 `sim.solvers.create_solver("mpm_tyx", model, **options)`。内置求解器名和构造器统一在 `sim.solvers.SOLVER_REGISTRY` 登记。

## 同步步进契约

`sim.Solver` 是结构化的 Python `Protocol`。新实现提供 `step(a, out, control, contacts=None, *, dt) -> StepReceipt` 即可参与同一循环；`dt` 以秒计。每种实现还要兑现以下运行语义。[协议](../../src/phymeo/sim/_solver.py) · [回执与逐世界进度](../../src/phymeo/sim/_receipt.py)

- **调用前**。检查输入与输出的布局、是否别名、控制映射、设备和接触来源。对不支持的外部 contacts 明确拒绝。前置参数错误可以抛出异常，应在写入或推进前发现。固定步长求解器须说明何时确定步长，以及不同步长请求如何处理。
- **`ACCEPTED`** 表示本次选定的所有世界完成请求的整步。`out` 可读并可作为下一步输入。同步接口返回时，后端应已完成保证这一语义所需的同步。
- **`REJECTED`** 表示已确认没有物理推进。保留最后接受的状态，候选结果不能当作下一状态。调用方可复用原缓冲区，按 `reason` 修改控制、求解预算或步长中该实现允许调整的项。
- **`PARTIAL` / `UNKNOWN`** 分别表示已有可确认的部分进展，或至少一个世界的推进程度无法确认。读取 `receipt.progress` 和 `receipt.reset_required`，按实现支持的重置或重建方式恢复。只有能证明未推进时，才允许把失败当作可直接重试的拒步。
- **资源与扩展能力**。工作区、设备流和私有缓存由绑定它们的求解器管理。有设备资源的实现应支持确定性释放，示例用 `with` 管理其生命周期。上下文管理、`close`、`reset`、局部世界重置、观测及设备异步接口按实现说明。`Stepper` 可用于需要候选验证或回退的底层路径；现有底层 `Stepper.step(model, state, inputs, dt)` 有独立契约，公共循环直接调用绑定后的 `solver.step`。[底层 Stepper](../../src/phymeo/runtime/stepper.py)

## 后续开发放在哪里

| 变更 | 实施方式 | 评审时验证什么 |
| --- | --- | --- |
| 优化现有求解器 | 在已有求解器内部替换候选对搜索、投影顺序、内核或工作区。 | 原公共示例原样运行；检查物理量、接触配对和提交时刻。性能改动在同场景、同设备与相同步长下比较。 |
| 为同一算法增加 CPU/GPU 或另一种执行后端 | 在模型绑定时选择执行实现，共用公共物理模型与接口。后端专用索引、设备缓冲、Host 和载荷清单由绑定维护。 | 换设备只改模型的 `device`；同设备换后端只改求解器配置。对照物理读数和回执。 |
| 接入新算法 | 在 `phymeo.sim.solvers` 提供 `SolverX(model)`，推荐沿用 `Solver` 前缀。在绑定处声明所需物理特征，直接复用现有模型布局与发布逻辑；新增物理量时先明确建模、控制、状态或观测的归属。 | 用一个最小独立 Python 算例覆盖建模到读回。若与现有求解器有共同能力，再把同一冻结模型对象交给两者，复用原步进循环。 |

接入代码从 [sim/solvers.py](../../src/phymeo/sim/solvers.py) 的公共导出开始。关节状态的模型校验、双缓冲发布和逐世界回执可复用 [FramePublisher](../../src/phymeo/sim/_publication.py)；粒子路径可参考 [SolverXPBD](../../src/phymeo/sim/_xpbd.py) 如何校验候选结果后再写入输出。涉及模型转换的改动优先复用已有编译器，后端本机数组和地址的转换放在对应绑定中。把用户可运行的算例和支持范围随实现一并更新，便于下一个求解器复用同一测试。

跨求解器的验收以可解释的物理参考和有单位的容差为准。例如两关节机械臂只给 yaw 施加 2 N·m，推进 1 ms，同时检查 yaw 和被惯性耦合带动的 slide、工具位置及姿态。针对支持的功能，再验证触限反力、接受后交换、拒步后从原状态重试；覆盖部分推进、未知结果或局部重置的实现，应分别验证其恢复边界。[公共契约测试](../../tests/sim_v1/test_solver_contract.py) · [机械臂解析参考与跨后端用例](../../tests/sim_v1/test_shared_joint_xpbd.py)

CUDA 开发机可以独立运行 XPBD 与 `mujoco_tyx` 双方对照。需要原生 PhyCore 时，集成机再对同一模型做三方验收，用 `--require-phycore-cuda` 将缺载荷作为配置错误处理。具体命令和载荷变量见[开发与集成验收](../development/interactive2-host-solvers.md)。已验证范围以对应测试为准；历史专项场景、异步接口和其他求解器各自的支持范围可查[场景迁移记录](../development/interactive2-validation.md)。
