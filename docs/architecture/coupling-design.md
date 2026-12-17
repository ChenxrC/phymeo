# 驱动与机械系统如何交换数据

如果双方各有独立的求解器，使用 [`SolverCoupled.from_solvers`](solver-exchange.md)。本页的 `SolverCoupled(mechanics, actuators=[...])` 专门处理已安装驱动与机械本体的交换。

同一个 `Actuator` 内可分别设置控制器与物理模型的时钟。联合调度器接收驱动和机械求解器，驱动内部的输入来源与采样规则见[公用驱动架构设计](actuation-design.md)。

本文说明驱动时钟与交换顺序。运行方式及后端支持范围见[联合步进](coupled-stepping.md)，可直接运行[机械臂与五种交换设置](../../examples/newton_style/coupled_drive.py)。

## 先配置各个物理系统，再组合

每个引擎管理自己的积分步长和内部子步。耦合器负责交换时刻、数据依赖和提交顺序。用户只在物理系统一侧配置一次步长。外部引擎已经配置好的积分器和步长随实例一起接入。

下面给已导入的机械臂安装电机。电机每 0.2 ms 更新，机械求解器每 1 ms 更新。默认按机械步交换，用户不必再指定任何时间参数。

```python
from phymeo import actuation as ac, sim
from phymeo.sim.solvers import SolverCoupled, SolverPhyCore

motor = builder.add_actuator(
    joint=yaw,
    model=ac.DCMotor(kt=0.2, resistance=2.0, supply_voltage=24.0),
    timestep=0.0002,
)

# 其他刚体、关节和驱动也在这里完成注册
model = builder.finalize()
state_in, state_out = model.state(), model.state()
control = model.control()
control.set_actuator(motor, duty=0.4)

with SolverPhyCore(model, timestep=0.001) as mechanics:
    solver = SolverCoupled(solver=mechanics, actuators=[motor])
    for _ in range(steps):
        result = solver.step(state_in, state_out, control)
        if result.status is not sim.StepStatus.ACCEPTED:
            raise RuntimeError(result.reason)
        state_in, state_out = state_out, state_in
```

一个通信段内，电机更新五次，机械系统推进一次。五次都可以使用同一份段初运动。更换耦合算法不会改动电机或机械的步长。

### 谁管理时间

| 位置 | 约定 |
| --- | --- |
| 控制器 | `PD`、`PID`、`ExternalController` 的 `timestep` 指定采样周期。省略时跟随模型步。控制采样可以落在尚未完成的电机步内 |
| 内置驱动 | `builder.add_actuator(..., timestep=h)` 把模型更新周期绑定到执行器实例。无独立时钟的理想驱动可按每次交换更新一次 |
| 外部驱动 | 已配置的后端负责内部积分。沿用 `ExternalModel.fixed_dt` 表达对外单次调用的固定时长。已声明时自动采用，重复声明且冲突时在推进前报错。同一多端口实例只有一份时钟 |
| 机械求解器 | 创建时给定 `timestep`，对外公开该值。固定步长后端继续遵守编译时约束。自适应后端自行选择内部步长 |
| 独立调用 `motor.step`、`mechanics.step` | 省略 `dt` 时各走自己的一个默认步。显式 `dt` 只请求该次推进时长，须符合后端能力，且不修改默认配置 |
| 联合调用 `solver.step` | 省略 `dt` 时默认交换一次，区间长度取机械求解器对外的默认步长。传入 `dt=H` 只指定这次通信区间。没有默认通信周期时才需要显式给出 H |

驱动实例根据已接受的时钟计算到期次数，机械适配器在通信区间内积分。内部积分步和对外调用周期可以不同。例如液压引擎在一次 0.4 ms 调用中已完成 8 个 50 μs 微步，框架只调用一次。当前外部驱动适配器须完整推进请求的时长，能从传入的记忆重算。提前返回或保持隐藏状态的引擎还需要专门的进度与恢复接口。

若用户显式指定 2 ms 通信段，0.2 ms 电机与 1 ms 机械分别走 10 步和 2 步，**只在段边界交换**。这与连续调用两次默认联合步有不同的反馈时序。只有机械适配器支持区间内多步和相应提交方式时才接受该请求。固定步长机械端无法准确落在通信点时，推进前报告不兼容的区间，不改写引擎步长。允许采样保持的离散驱动可保留余量，按实际到期时刻更新。

## 普通电机从两步开始

在另一个等步长例子中，电机和机械系统都已配置为 1 ms。电机读段初关节位置和速度，机械求解器用刚算出的电机力矩。用户可以在中间检查或修改将要施加的力。

```python
for _ in range(steps):
    motor.step(state_in, state_out, control)
    shaft_torque = state_out.actuator(motor).effort
    joint_torque = control.joint_f[model.joint_dof(yaw)]

    result = mechanics.step(state_in, state_out, control)
    if result.status is not sim.StepStatus.ACCEPTED:
        raise RuntimeError(result.reason)
    state_in, state_out = state_out, state_in
```

每个区间只能选一种推进方式。独立调用时由用户安排顺序和次数，联合调用时由框架协调参与者到达交换点。两种默认写法都没有预测、插值、历史拟合或重复试算。**引擎管理积分，耦合方法决定本段能读到什么，需要估计未知量时才选预测器。**

## 用户先选交换顺序

设一个通信区间为 `[tₙ, tₙ₊₁]`。段初已有机械运动 `xₙ = (qₙ, vₙ)` 和最近一次已接受的执行器出力 `fₙ`。本段算出的末次出力记为 `f_end`。先假定传动比为 1，所有力都沿同一坐标轴。

| `method` | 本段机械系统用什么 | 本段驱动用什么 | 需要预测吗 |
| --- | --- | --- | --- |
| `GaussSeidel()` | 驱动先走，得到 `f_end` 后机械再走 | 默认用 `xₙ` | 不需要 |
| `GaussSeidel(average_effort=True)` | 驱动先走，汇总本段实际产生的载荷 | 默认用 `xₙ` | 不需要 |
| `Jacobi()` | 在段初固定 `fₙ` | 在段初固定 `xₙ` | 不需要 |
| `FixedPoint()` | 本轮试算产生的载荷 | 首轮从 `xₙ` 开始，后续轮用同段机械试算结果 | 不需要，预测可用于初猜 |

这里的 Gauss–Seidel 和 Jacobi 均指一次显式交换。Gauss–Seidel 先驱动后机械。Jacobi 允许两侧并行计算，单线程依次调用也成立。两者的区别是能否读取另一侧**本段刚产生的值**。默认省略 `method`，或沿用 `Explicit()`，都选择驱动先走的一次交换。

```text
GaussSeidel    xₙ ──→ 驱动推进 ──→ 新载荷 ──→ 机械推进 ──→ 接受

Jacobi         xₙ ──→ 驱动推进 ──→ 新的驱动状态 ─┐
               fₙ ──→ 机械推进 ──→ 新的机械状态 ─┴─→ 检查两侧进度

FixedPoint     同一段初帧 ──→ 驱动试算 ──→ 机械试算 ──→ 检查残差
                    ↑                                 │
                    └──── 未收敛，丢弃候选并修正猜测 ──┘
                         收敛后只发布一次
```

**一个能区分三种时序的小例子。** 段初力矩 2 N·m，本段两个等长微步依次输出 4、8 N·m。串行默认施加 8，串行平均施加 6，Jacobi 默认施加 2。若段初独立预测得本段均力矩 5，带出力预测的 Jacobi 施加 5，结束后用实测的 6 更新历史。四种方式的末次电机读数都是 8。迭代方法在同一时间区间反复试算，不能把各轮的力放在一起取平均。

## 预测器是可选的工具

算法只规定数据在何时可见。预测器读取允许使用的数据，给出一个估计值。算法禁止按 DMDc、线性外推或神经网络的具体类型选择流程。未配置预测器时直接读已接受值，连常数预测器也无需创建。

| 接口 | 使用者与时机 | 预测目标或作用 |
| --- | --- | --- |
| `motion_predictor` | 显式方法在段初，迭代方法在首轮之前 | 估计本段终点运动。默认保持段初运动 |
| `interpolation` | 已有两端运动、需要中间时刻时 | 按实际采样时间计算反馈。默认线性。只有一个右端采样时直接取终点 |
| `effort_predictor` | Jacobi 在双方启动前 | 估计本段每个机械端口的时间平均力或力矩。省略时保持已接受端口出力 |
| `average_effort=True` | Gauss–Seidel 或 FixedPoint 在每轮驱动算完后 | 使用本段已计算的广义载荷的时间平均值 |
| `relaxation` | FixedPoint 的两轮试算之间 | 用残差修正下一轮运动猜测 |

配置 `effort_predictor` 已足以请求预测，用户无需再指定 `PREDICTED_MEAN`。这里明确把出力预测的目标定为本段平均端口力。将来如需预测端点或完整波形，需分别定义其时刻及量纲，不能把端点预测直接当作均值。

对于串行方法，驱动已算出本段实际样本，无需出力预测选项。对于 Jacobi，机械侧启动前还拿不到本段实测均力，因此不接收 `average_effort=True`。对于 FixedPoint，预测只给初猜，随后轮次应使用新试算值。连续用一个预先锁定的力重试无法修正驱动力与运动之间的反馈。

## 三个案例的调用方式

假设驱动与机械求解器都已配置好各自的时间步长。用 `from phymeo import coupling` 与 `from phymeo.sim.solvers import SolverCoupled` 导入入口。耦合器只接收已配置的物理系统和交换方法。RobotR3 与双缸段落展示旧案例的接入位置，具体预测器和模型文件由应用提供。

### 电机五个子步，机械一步

```python
solver = SolverCoupled(
    solver=mechanics,
    actuators=[motor],
    method=coupling.GaussSeidel(average_effort=True),
)
result = solver.step(state_in, state_out, control)
```

平均使用本段的五个实测样本。去掉 `average_effort=True` 即取最后一次出力。两种配置都不需要运动预测。

### RobotR3 六轴驱动

六轴驱动的对外步长为 1 ms，机械引擎为 2 ms。六个端口随同一个驱动实例推进。

```python
solver = SolverCoupled(
    solver=mechanics,
    actuators=[drive],
    method=coupling.Jacobi(motion_predictor=rotor_predictor),
)
result = solver.step(state_in, state_out, control)
```

一个外部模型绑定六个转动端口，共用一份记忆。机械侧用段初已锁定的六轴力矩。驱动侧从段初转子运动插值到预测终点，走两个微步。本段产生的力矩留给下一段。若不需要运动预测，写 `Jacobi()` 即可。当前初始端口出力为零。已知预载时可以在第一段的 `exchange` 中写入相应的广义力。

`rotor_predictor` 由应用提供。复原旧版时需保留逐轴转子坐标、初始角度偏置、正则化增量拟合和法兰反馈的采样时序。现有通用关节 DMDc 的窗口长度相同也不保证算法相同。原 ME 文件的积分器与机械 XML 的弹性传动仍属后端接入工作。

### 双缸液压系统

机械引擎每 0.4 ms 推进一步。液压引擎自行配置 50 μs 积分步长，适配器负责区分逐步调用与整段调用。

```python
# 两侧都用段初量
method = coupling.Jacobi()

# 如需旧案例的双向预测，用下列配置替换上面的 method
method = coupling.Jacobi(
    motion_predictor=stroke_predictor,
    effort_predictor=force_predictor,
    interpolation=coupling.Hermite(),
)

solver = SolverCoupled(
    solver=mechanics,
    actuators=[hydraulics],
    method=method,
)
result = solver.step(state_in, state_out, control)
```

逐步后端调用八次，整段后端调用一次。两个端口共享油源时每个液压步只推进一次共同模型。[双缸区间示例](../../examples/newton_style/interval_hydraulics.py)使用 `InputPort(..., source="motion.position", at=0.5)` 读取每个液压步中点的运动。采样沿用当前耦合算法选定的轨迹。无预测时保持当前运动。均力按适配器可见的出力样本计算，仅提供末次力的黑盒无法恢复内部均力。

预测器可由任意满足输入输出契约的实现提供。旧均力模型用段初行程、速度、上段实测均力和本段阀闭度，预热时保持瞬时力。当前通用 DMDc 的训练特征不同。要用现有算法试验，可将上述两个参数分别设置为独立的 `coupling.DMDc(window=20)`。原普通双缸模型若整段保持预测终点，适配器应直接取终点并保持，不能改成八次线性插值。

## 实现边界

```text
Simulation    ModelBuilder / State / Control / StepReceipt
Actuation     Actuator / Models / Backends / Transmissions
Solvers       SolverCoupled / 现有机械求解器
Coupling
├── algorithms       GaussSeidel / Jacobi / FixedPoint / 自定义 CouplingAlgorithm
├── predictors       独立预测工具，按需使用
├── interpolation    Linear / Hermite
└── relaxation       Aitken
```

- `SolverCoupled` 复用现有模型、控制与双缓冲区，负责确定下一交换时刻、检查能力、汇总进度及接受后的历史更新。参与者自行管理步长和余量。真实物理时钟仍随已接受的仿真状态或外部引擎状态保存，便于同一模型的不同仿真实例独立运行。
- `CouplingAlgorithm` 决定读取顺序、是否重复试算和什么时候交换。用户可以自定义算法，不需要新建一份机械状态或公开的上下文对象。显式方法共享时钟与投影代码，各自实现数据可见性规则。
- `Actuator` 读取已有 `State` 或独立预测快照，推进自己的物理状态，产生各端口的真实出力。`Transmission` 提供位置、速度与力的映射。模型类型为电机、液压或外部黑盒都遵循同一接口。
- 预测工具只读已接受的数据和已知命令，返回运动快照或按端口排序的出力估计。运动和出力可独立更换，历史按任务、世界和连续时间段隔离。预测阶段不训练，只有整段接受后才更新。时间序列断开或重置后重新预热。
- 现有接触、柔体的内部约束迭代仍由机械求解器负责。本设计只处理已注册驱动与一个机械求解器之间的通信。

### 数据从哪里读

| 量 | 读取位置 |
| --- | --- |
| 段初运动、段初驱动输出 | `state_in.joint_q`、`state_in.joint_qd`、`state_in.actuator(drive)` |
| 最后一次真实驱动输出 | 接受后的 `state_out.actuator(drive).effort` 或 `.ports[name].effort` |
| 即将送入机械求解器的载荷 | 机械步前的 `control.joint_f`、`control.site_f`，如需保存应复制 |
| 机械驱动通道的实际回读 | 后端提供的 `state_out.drive_effort`，不可用时保留缺失。安装点载荷、接触力与驱动通道分开 |
| 区间实测均力、预测采用值、子步数、迭代残差 | 复用 `result.diagnostics["coupling"]`，按端口名、世界和驱动标识区分 |

串行的 `exchange(samples, control)` 在驱动算完、机械启动前运行。Jacobi 的相同钩子只能看到段初已接受的驱动样本与本段已选机械输入，回调结束即冻结。两侧都完成之后，用户从输出帧读取新值。迭代时钩子可能重复调用，用户不应在钩子中提交物理状态。

### 时钟、传动与提交

1. 对每个驱动按到期时刻推进。无到期子步时保持上一端口值，用当前真实构型重新投影。若慢速驱动的单步跨过多个通信点，保留它实际需要的运动与命令历史，或明确采用采样保持。不能把末段的插值曲线默认为整个驱动步的历史。
2. 实测平均按时间加权。对右端采样，截取首个样本覆盖的本段时长，末样本保持到段尾。若后端返回冲量，除以覆盖时长一次。运动相关传动逐样本投影后再平均，保持或段初预测的端口力按段初构型投影。不同驱动投到同一自由度时累加各自贡献。
3. Jacobi 在双方启动前先固定各自输入。当前按顺序执行，回调返回时复制投影载荷，后续驱动输出与之前保存的数组视图均无法修改本段机械输入。
4. FixedPoint 每轮从同一份已接受的物理记忆开始，丢弃上一轮临时积分和均力。纯试算后端可重算，支持挂起试算的后端使用 `commit/rollback`，支持检查点的后端可通过适配器进行保存和恢复。不具备恢复能力的外部引擎仅允许相符的单向推进方案。
5. 整段接受只发布一次。拒步不更新预测历史。若不可回退的外部参与者已经前进，保留真实进度并要求恢复，不能把它报告为可安全重试的零进度拒步。部分世界成功或进度未知时按回执恢复。

## 旧接口迁移

| 现有调用或实现 | 目标设计 |
| --- | --- |
| `SolverCoupled(mechanics, actuator_dt={motor: h})` | 在创建电机时设置一次 `timestep=h`，耦合时只传 `actuators=[motor]`。旧入口仅给未声明周期的驱动提供兼容值，冲突时提示迁移 |
| 每次联合步都写 `dt=mechanical_dt` | 机械求解器公开默认步长，联合步可省略 `dt`。显式指定 `dt` 只改变本次交换间隔 |
| 手动两个 step、默认 `SolverCoupled`、`Explicit()` | 保留行为，默认选择一次驱动优先的 Gauss–Seidel |
| `Explicit(effort_transfer=END)` | `GaussSeidel()` |
| `Explicit(effort_transfer=MEAN)` | `GaussSeidel(average_effort=True)` |
| `Explicit(effort_transfer=START)` | 两侧都只用段初数据时选 `Jacobi()` |
| `Explicit(effort_transfer=PREDICTED_MEAN, effort_predictor=p)` | `Jacobi(effort_predictor=p)` |
| `FixedPoint` 使用末值或实测均值 | 保留收敛控制，改为可选 `average_effort` |
| 旧回调依赖本段新样本，或迭代使用固定的预测力 | 保留原路径并提示复核时序，不能静默迁为 Jacobi |

相关回归测试见[时钟与交换顺序](../../tests/sim_v1/test_coupling_intervals.py)、[联合步进](../../tests/sim_v1/test_solver_coupled.py)及[多端口与真实 FMU](../../tests/sim_v1/test_multiport_actuation.py)。

### 验收条件

- 只配置驱动与机械系统的步长，默认联合步不再提供任何数字。对 0.2 ms 电机和 1 ms 机械系统，单段五个电机步、一个机械步。切换算法后各自周期不变。
- 逐步液压后端与内含八个微步的区间后端使用同一段用户代码，均只推进 0.4 ms。固定步长冲突在任一后端开始推进前报告。
- 同步普通电机和手动两步逐帧一致，默认路径不调用任何预测器或插值器。
- 同一段初条件下，Jacobi 互换两侧调用顺序结果一致。改变本段驱动末次输出不会改变本段已锁定载荷。
- 0.4 ms 驱动搭配 1 ms 机械步，连续五段子步数为 2、3、2、3、2。慢速驱动无到期时不凭空生成出力。两台驱动共用关节时只替换各自贡献。
- 同一 FMU 的旋转端口与直线端口共用时间，分别验证齿轮、安装点的投影和可见的末次出力。
- 双缸预测误差用实际均力计算。历史不足时使用已声明的预热值。更换预测算法不得改变求解顺序、物理步数和提交次数。
- 强制不收敛或拒步后，两侧可恢复状态和学习历史均回到段初。恢复后重试与从同一帧重新推进相符。
