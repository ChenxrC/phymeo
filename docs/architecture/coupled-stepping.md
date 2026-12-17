# 驱动器、预测器与机械求解器的联合步进

从手动两步到串行、段初锁定和反复试算的设计说明见[驱动与机械系统如何交换数据](coupling-design.md)。

[可运行案例](../../examples/coupling/README.md)包含弹簧质量块、RobotR3、四套双缸机构和 DualWheel W01。各脚本展示了模型接线、步长设置、耦合方法及机械端实际收到的载荷。

| 扩展位置 | 责任 |
| --- | --- |
| [SolverCoupled](../../src/phymeo/sim/_solver_coupled.py) | 验证驱动器、管理步进与恢复、传递 StepReceipt |
| [耦合算法](../../src/phymeo/coupling/algorithms/) | 调度子步，选择交换时刻、试算方式和收敛条件 |
| [预测器](../../src/phymeo/coupling/predictors/) | 可选地估计终点运动或本段端口均力 |
| [出力选择](../../src/phymeo/coupling/effort.py) | 选择本段使用的驱动力或力矩，保留驱动器真实末次输出 |
| [插值](../../src/phymeo/coupling/interpolation.py) | 计算各驱动子步的机械反馈 |
| [松弛](../../src/phymeo/coupling/relaxation.py) | 调整同一通信区间内下一轮的猜测值 |

已有 `motor.step(...)` 与 `mechanics.step(...)` 两行调用可以继续使用。需要复用调度、插值或迭代逻辑时，用 `SolverCoupled` 包装已创建的机械求解器。两种方式共用模型、控制命令、传动绑定和状态缓冲区。每个通信区间只选一种调用方式，避免同一个物理模型重复推进。

## 从一个机械臂开始

在仓库根目录执行 `python examples/newton_style/coupled_drive.py`。这个 [Host 示例](../../examples/newton_style/coupled_drive.py) 依次运行串行末值、串行平均、Jacobi 保持、Jacobi 双向预测和不动点迭代，打印模型时间、力矩和迭代信息。

下面的代码假定已导入机械臂，`yaw` 是其中的转动关节。

```python
from phymeo import actuation as ac, coupling, sim
from phymeo.sim.solvers import SolverCoupled, SolverPhyCore

motor = builder.add_actuator(
    joint=yaw,
    model=ac.DCMotor(kt=0.2, resistance=2.0, supply_voltage=24),
    timestep=0.0002,
)
model = builder.finalize()
state_in, state_out = model.state(), model.state()
control = model.control()
control.set_actuator(motor, duty=0.4)

with SolverPhyCore(model, timestep=0.001, use_mujoco_tyx=True) as mechanics:
    solver = SolverCoupled(solver=mechanics, actuators=[motor])

    for _ in range(100):
        result = solver.step(state_in, state_out, control)
        if result.status is not sim.StepStatus.ACCEPTED:
            raise RuntimeError(result.reason)
        state_in, state_out = state_out, state_in
        print(state_in.actuator(motor).effort, result.diagnostics["coupling"])
```

默认每个机械步交换一次。示例中的电机走五个 0.2 ms 步，机械走一个 1 ms 步。传入 `solver.step(..., dt=0.002)` 时，电机走十步，机械走两步，整段交换一次，发布一帧。可通过 `result.diagnostics["coupling"]` 的 `substeps` 和 `mechanical_substeps` 分别查看各驱动组、各世界的步数。机械求解器的生命周期由创建它的调用者管理。要重置本次仿真，调用 `state_in = solver.reset()`，并分配新的 `state_out = model.state()`。

## 谁决定推进次数

| 设置 | 行为 |
| --- | --- |
| 注册驱动时指定 `timestep` | 该执行器按自己的周期到期。0.4 ms 电机与 2.5 ms 泵搭配 1 ms 机械步，前五段分别走 2、3、2、3、2 步和 0、0、1、0、1 步 |
| 外部模型指定 `fixed_dt` | 注册时自动继承。外部程序内部的更小积分步仍由外部程序管理 |
| 未配置周期 | 联合调用时每段一次，独立调用时需提供 `dt` |
| 旧参数 `actuator_dt` | 只用于补充未配置的周期。与驱动声明冲突时提前报错 |
| `actuators=model.actuators` | 使用已编译的批次。不能同时调度批次和其中的某个成员 |

`SolverArticulation(model, timestep=h)` 的默认 Host 适配器允许最后一步缩短到通信边界。未设置机械周期时需显式传入 `dt`。`SolverPhyCore` 和 `SolverMuJoCo` 的独立 `step()` 仍走一个编译步，`step_interval(..., dt=H)` 支持整数倍区间。联合调用会自动选择入口，区间不兼容时在推进驱动前报错。固定步长引擎部分推进后再拒绝，回执保留已知进度并要求重置。

每台驱动从 `state_in.actuator(drive).time` 接着走，直到再走一步就会超过区间终点。保留不足一个完整周期的时间差。未到期的驱动保持上次接受的端口出力，按本帧真实构型重新投影。驱动首次出力前为零。固定步长、子步能力在推进前检查。

**一个注册实例对应一个物理时钟。** 四台电机装在一个 FMU 中时，给该驱动设置一个周期。每个子步只推进一次 FMU。四个端口共用模型记忆，经各自的传动映射到关节或安装点。接线方式见[多端口外部模型](actuator-models.md)。

## 运动和力在哪里交换

1. 默认 `GaussSeidel()` 让驱动读段初运动，机械读驱动本段末次投影。设置 `average_effort=True` 可按实际覆盖时间加权平均各子步的投影。串行回调看到本段真实末次输出。
2. `Jacobi()` 用段初出力和段初运动。回调在驱动计算前运行，看到段初样本和选定的机械载荷。回调返回时冻结载荷，随后产生的电机输出只写入候选状态。当前实现按顺序执行两侧计算。
3. `FixedPoint()` 从同一初始帧重复试算，收敛后只提交一次。它也支持 `average_effort=True`。每轮单独计算均值。
4. 三种方式都可以省略预测器。指定 `motion_predictor` 后，若需要中间时刻的反馈，才在段初和预测终点之间插值。只有整段接受后才更新预测历史。

```python
def exchange(samples, control):
    if motor in samples:
        print(samples[motor].effort)  # 电机轴力矩
    print(control.joint_f, control.site_f)
    # 按需编辑数组。保存数据时用 .copy()

method = coupling.GaussSeidel(
    motion_predictor=coupling.DMDc(window=64, min_samples=4),
    interpolation=coupling.Hermite(),
    exchange=exchange,
)
```

串行和迭代方法在没有驱动到期时跳过 `exchange`。Jacobi 在段初仍允许检查保持的载荷。回调只编辑 `joint_f`、`site_f`，命令请在本段开始前设置。迭代时回调可能运行多次，需记录最终结果时以接受后的 `state_out` 为准。

### 为 Jacobi 选择预测器

```python
method = coupling.Jacobi(
    motion_predictor=coupling.DMDc(window=20),
    effort_predictor=coupling.DMDc(window=20),
    interpolation=coupling.Hermite(),
)
```

运动预测和出力预测可独立启用。`effort_predictor` 直接给出本段各端口的平均力或力矩预测。出力 DMDc 根据上一段实测端口均力、关节状态及控制命令拟合下一段端口均力，预热时保持已接受的出力。每个有历史的预测器使用单独实例。可从 `result.diagnostics["coupling"]` 查看 `effort_ports`、`selected_effort` 和 `mean_effort`，分别对应端口顺序、选用的端口力、实测端口均力。机械驱动通道的实际读数还受传动、回调和限幅影响。

旧入口 `Explicit`、`predictor` 和 `EffortTransfer` 继续可用。旧 `START` 和 `PREDICTED_MEAN` 回调能看到本段最新样本。需要在段初锁定双方输入时使用 `Jacobi`。

## 预测器与插值器

| 组件 | 含义 |
| --- | --- |
| `coupling.Constant()` | 保持机械步首位置与速度 |
| `coupling.Linear()` | 按当前速度外推终点位置，保持速度 |
| `coupling.DMDc()` | 在有限历史窗口内用最小二乘拟合 `x[k+1] = A x[k] + B u[k]`。状态是关节位置和速度，输入是接受后的关节驱动力 `drive_effort`，预测时保持上次出力 |
| `coupling.interpolation.Linear()` | 在初始和预测终点之间分别线性插值位置和速度，默认使用 |
| `coupling.Hermite()` | 三次 Hermite 位置插值，取曲线导数作为速度 |

内置运动外推和 Hermite 用于标量关节。浮动基座和四元数姿态需要合适的几何积分与插值。DMDc 当前面向单世界、等通信周期的关节系统，未将独立的安装点力和接触力纳入输入。样本不足、读不到关节驱动力或通信周期变化时，先用匀速外推。每个独立仿真使用各自的有状态预测器。

## 不动点迭代与后端契约

```python
from phymeo.sim.solvers import SolverArticulation

state_in, state_out = model.state(), model.state()
with SolverArticulation(model, timestep=0.001) as mechanics:
    solver = SolverCoupled(
        solver=mechanics,
        actuators=[motor],
        method=coupling.FixedPoint(
            motion_predictor=coupling.Linear(),
            interpolation=coupling.Hermite(),
            relaxation=coupling.Aitken(),
            tolerance=1e-6,
            velocity_tolerance=1e-5,
            max_iterations=20,
        ),
    )
    result = solver.step(state_in, state_out, control)
```

使用一个全新的 Host 机械系统和它的初始状态。每轮从同一区间起点的驱动记忆和机械状态重算。算法比较猜测终点与试算终点的关节位置、速度，分别除以位置和速度容差，取最大绝对值。诊断字段 `residual` 为这个无量纲数，值不大于 1 即收敛。固定松弛可直接给数值，也可用 `Aitken()` 利用相邻残差调整权重。迭代耗尽返回 `REJECTED`，两侧物理时间保持不变。

| 参与者 | 支持范围 |
| --- | --- |
| `SolverPhyCore` | 支持显式方法和 `FixedPoint`。`trial_step` 可试算一个或多个固定子步，收敛后 `commit()` 直接发布候选结果。`rollback()` 丢弃整个通信段 |
| `SolverMuJoCo` | 可用显式方法。公开层缺少 `trial_step`，在构造 `FixedPoint` 耦合时拒绝该组合 |
| `SolverArticulation(adapter="host_robot")` | 提供只读 `trial_step(a, out, control, dt=h)`。在场景发布前返回独立快照。收敛时用保留的载荷再做一次正式机械步。其他关节适配器不声明该能力 |
| 具有挂起候选的机械适配器 | 需声明 `trial_step=True, rollback=True`，试算返回带起点 stamps 的候选快照。收敛调用 `commit()` 发布并返回 `StepReceipt`，未收敛调用 `rollback()`。明确拒步时试算应自行清理并返回拒步回执 |
| 驱动器 | 不动点迭代要求可以重复试算和丢弃候选。外部适配器须保证从已接受的记忆可靠重算。仅能向前运行的外部实例没有该保证 |

### SolverPhyCore 与 MRDF 驱动

假设 `drive` 已绑定到 `model`，电驱步长 0.125 ms，机械步长 1 ms。可直接使用下面的写法。每轮迭代从同一已接受状态计算 8 个电驱子步，再试算机械系统。收敛时只有一个新的机械帧和一份新的驱动历史。

```python
from phymeo import coupling, sim
from phymeo.sim.solvers import SolverCoupled, SolverPhyCore

state_in, state_out = model.state(), model.state()
with SolverPhyCore(model, timestep=0.001, use_mujoco_tyx=True) as mechanics:
    solver = SolverCoupled(mechanics, [drive], method=coupling.FixedPoint())
    result = solver.step(state_in, state_out, control)
    if result.status is sim.StepStatus.ACCEPTED:
        state_in, state_out = state_out, state_in
        print(result.diagnostics["coupling"]["iterations"])
```

通常由 `FixedPoint` 选择提交或丢弃。自己实现耦合算法时，`mechanics.trial_step(state_in, state_out, control, dt=...)` 接收本轮的载荷，成功时返回独立的 `StateSnapshot`。快照中的位置和速度对应区间末，提交标记仍取自区间起点。修改快照不会改写待提交结果。求解器会保留两个状态缓冲，直到本轮调用一次 `commit()` 或 `rollback()`。试算返回 `StepReceipt` 时已经结束本轮，按回执处理。丢弃后重新调用驱动，生成下一轮载荷。

原生 CUDA 通过同一个执行票据完成全部子步，提交前保留上一份已接受的状态。MuJoCo TYX 在首次试算时分配工作区，按设备复制积分状态和输入，包括约束求解的热启动数据。两条路径都在每个机械子步重新计算关节控制力。普通 `step()` 和 `step_interval()` 沿用直接推进路径。`rollback()` 只适用于未提交的试算。提交结果不确定时需要完整重置。参见[试算测试](../../tests/sim_v1/test_phycore_trial.py)和[真实四轴电驱测试](../../tests/sim_v1/test_mrdf_native.py)。

只声明检查点能力的后端还需要适配上述试算契约。保留一个 Python 状态副本不会恢复外部引擎。只在 `ACCEPTED` 时交换整帧，`PARTIAL` 按机械求解器的世界进度处理，`UNKNOWN` 需要恢复。若自定义学习钩子在提交后抛错，回执保留真实机械进度，并在 `diagnostics["coupling_history_error"]` 中记录原因，下一步前需重置。

## 复现双端口 FMU 的迭代过程

装有 OpenModelica 和 FMPy 时，在仓库根目录运行以下测试。该测试在临时目录编译仓库自带的 [SharedHydraulicDrive.mo](../../examples/newton_style/SharedHydraulicDrive.mo)，将一个液压缸和一台回转电机接到同一机械臂。接线代码见 [multiport_actuator.py](../../examples/newton_style/multiport_actuator.py)。

```shell
python -m pytest tests/sim_v1/test_multiport_actuation.py -k openmodelica -q
```

该例中通信区间为 1 ms，FMU 每个子步为 0.5 ms，每次试算两个端口同时更新。程序检查每段只发布一个机械帧，并核对 FMU 记忆中的时间是否与机械时钟一致。不同模型的收敛次数取决于容差和物理参数。

## 扩展算法

自定义预测器只需要实现 `predict(state, *, dt)`。返回输入帧表示保持，或返回经修改的 `state.snapshot()`。允许实现 `update(state_in, state_out, *, dt)` 和 `reset()` 管理历史。需要接管求解顺序时继承 `coupling.CouplingAlgorithm`。

```python
class Synchronous(coupling.CouplingAlgorithm):
    def step(self, solver, actuators, state_in, state_out, control, *, dt, contacts=None):
        if dt != solver.timestep or any(h != dt for h in actuators.values()):
            raise ValueError("Synchronous requires equal configured timesteps")
        for drive in actuators:
            drive.step(state_in, state_out, control)
        return solver.step(state_in, state_out, control, contacts=contacts)
```

这里的 `actuators` 是注册对象到周期的只读映射。示例专用于同步系统。扩展方法可通过 `validate(solver, actuators)` 检查能力。当前 `SolverCoupled` 协调已注册驱动器与一个机械求解器，刚柔接触、约束和碰撞仍由机械求解器处理。
