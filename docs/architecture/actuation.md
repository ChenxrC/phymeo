# PhyMeo 执行器架构

本文说明当前可用接口。完整的输入来源、独立时钟和多端口设计见[公用驱动架构设计](actuation-design.md)。[双轴控制示例](../../examples/newton_style/external_controller.py)可在 CPU 上直接运行。

选择丝杠、齿轮、差动器、曲柄滑块和绳索等连接方式，参见[传动库](transmissions.md)。跨两个刚体安装液压缸或电动推杆时，参见[安装点与两点传动](site-point-to-point.md)。

[公共同步步进](public-solver-path.md)负责推进机械系统和提交状态。`phymeo.actuation` 负责从控制命令和步首机械状态计算广义力，并为各组件生成候选记忆。

新增内置模型或接入外部黑盒前，请阅读[执行器模型架构与接入指南](actuator-models.md)。[外部电机示例](../../examples/newton_style/external_actuator.py)可直接用 Host 运行，展示了电压命令、轴速反馈、电流与铜耗读回。

Newton 1.9.0 电机、PID、力矩转速与电流限制的接入示例、实测曲线和复现方法见 [Newton 执行器的 TYX 迁移](../reports/newton-actuation/README.md)。

## 电机接入 SolverPhyCore

[完整示例 dc_servo.py](../../examples/newton_style/dc_servo.py) 使用仓库自带的机械臂。安装带 TYX 支持的 PhyMeo 后，从仓库根目录运行 `python examples/newton_style/dc_servo.py --device cpu`，也可以指定 `--device cuda:0`。首次使用需要编译内核。

完整示例在 CPU 和 CUDA 上均使用 TYX 机械求解路径，步长为 1 ms。前 500 步目标为 0.08 rad，后 500 步目标为 −0.04 rad。实测第 500 和第 1,000 步的关节角分别为 0.08165 和 −0.04164 rad。起步时电流达到 4 A 上限，电机轴力矩为 0.8 N·m，经过 8 倍理想减速后关节力矩为 6.4 N·m。

下面的最小示例保持一个固定目标。

```python
from pathlib import Path
from phymeo import sim
from phymeo.actuation import CurrentDutyLimit, DCMotor, FixedGear, PID, Signal
from phymeo.sim.solvers import SolverPhyCore

builder = sim.ModelBuilder(gravity=(0, 0, 0))
robot = builder.add_urdf(Path(sim.__file__).with_name("arm.urdf"))
joint = builder.lookup(robot, "joint", "yaw")
servo = builder.add_actuator(
    joint=joint,
    timestep=0.001,
    controller=PID(kp=1.0, ki=0.4, kd=0.08, integral_max=0.035, output=Signal.DUTY),
    motor=DCMotor(kt=0.2, resistance=2.0, supply_voltage=24),
    transmission=FixedGear(ratio=8),
    limits=CurrentDutyLimit(max_current=4, max_duty=0.85),
)

model = builder.finalize()
state_in, state_out = model.state(), model.state()
control = model.control()

with SolverPhyCore(model, timestep=0.001) as solver:
    control.set_position(servo, 0.08)
    for step in range(100):
        servo.step(state_in, state_out, control)
        result = solver.step(state_in, state_out, control)
        if result.status is not sim.StepStatus.ACCEPTED:
            raise RuntimeError(result.reason)
        state_in, state_out = state_out, state_in

    sample = state_in.actuator(servo)
    joint_torque = solver.observe_joint_effort(state_in, joint).drive
    print(sample.electrical.motor_current, sample.effort, joint_torque)
```

注册返回的 `servo` 是已绑定的 `Actuator`，可直接读取 `servo.controller`、`servo.model` 和 `servo.transmission`。组件式注册时，PD 或 PID 配直流电机默认输出占空比，内置电机跟随模型设备。示例中的 PID 增益作用于电机轴侧误差。只给 `controller` 表示理想出力，只给 `motor=DCMotor(...)` 表示开环占空比控制。

`model.joint_target_mode(joint)` 按关节的驱动通道和增益报告机械侧目标模式，外接伺服通常为 `sim.JointTargetMode.EFFORT`。用户给的是位置目标，PID 给电机的是占空比，求解器收到的是力矩。这三个量分别属于命令、控制器输出和机械接口。

可选 `command_interface=Delay(steps=2)` 将命令推迟两个驱动子步，启动时用复位默认命令填充。延迟历史随帧提交和复位。默认 `effort_mode=EffortMode.EXPLICIT`，隐式执行器策略暂未接入，选择后在构建阶段报错。

| 调用 | 输入含义 |
| --- | --- |
| `control.set_position(servo, 0.08, velocity=0.0)` | 单关节固定传动的关节侧目标，示例自动换算为电机侧 0.64 rad。速度同样乘传动比，前馈保持控制器输出单位。 |
| `control.set_actuator(servo, q=0.64)` | 直接更新执行器侧目标。多关节传动和非线性传动使用此接口。 |
| `control.set_actuator(open_loop, duty=0.4)` | 无控制器的直流电机，直接输入占空比。 |
| `control.set_actuator(ideal, effort=1.0)` | 无控制器的理想驱动，直接输入力或力矩。 |

## 给控制器设置独立周期

普通电机只需在注册时传入控制器。下面的 PID 每 1 ms 计算一次占空比，电机每 125 µs 用当前转速重新计算电流和力矩。省略 PID 的 `timestep` 时，PID 每个电机步都计算一次。

```python
from phymeo import actuation as ac

drive = builder.add_actuator(
    joint=joint,
    controller=ac.PID(kp=1.0, ki=0.4, kd=0.08, timestep=0.001),
    model=ac.DCMotor(kt=0.2, resistance=2.0, supply_voltage=24.0),
    timestep=0.000125,
)
model = builder.finalize()
control = model.control()
control.set_position(drive, 0.08)
```

`drive.step(...)` 推进一步电机，同时处理该步内到期的控制采样。机械步长为 1 ms 时，可手动连续调用八次 `drive.step(...)`，再调用一次机械求解器。也可选择 [SolverCoupled](coupling-design.md) 安排这些子步。

| 想读什么 | 机械步接受并交换状态后 |
| --- | --- |
| 控制器最近一次给出的占空比 | `state_in.actuator(drive).outputs["controller.duty"]` |
| 控制采样时间、已完成的电机时间 | `sample.controller_time`、`sample.time`，其中 `sample = state_in.actuator(drive)` |
| 实际电枢电流与轴力矩 | `sample.electrical.motor_current`、`sample.effort` |

### 外部控制器和物理模型分别配置

`ExternalController` 与 PD、PID 使用同一个 `controller=` 参数。控制器的输入可来自 `command`、`motion`、`sensor.<名称>` 和 `model.<名称>`。模型可同时接收控制器输出、机械运动和用户命令。下面的控制器接收两路目标、两路测量和母线电压，向设备发出两路占空比。

```python
controller = ac.ExternalController(
    backend=control_backend,
    timestep=0.001,
    inputs={
        "target": ac.InputPort("ref", source="command", shape=(2,)),
        "axes": ac.InputPort("axes", source="sensor.axes", shape=(2,)),
        "bus_voltage": ac.InputPort("bus", source="model.bus_voltage", default=24.0),
    },
    outputs={"duty": ac.OutputPort("u", shape=(2,))},
)

# 在物理模型的 inputs 中声明接收端
motor_inputs = {"duty": ac.InputPort("duty", source="controller.duty")}
```

`unit` 和 `shape` 都可省略。这里使用没有文件描述的 Python 后端，控制器声明一次两路输出，模型输入就能继承长度。FMU、MRDF 可以直接从文件读取这两项，详见[信号单位与形状](actuator-models.md#信号单位与形状)。

应用只写公开目标 `control.set_actuator(drive, target=(0.2, 0.4))`。`sensor=` 所接的传感器通过 `signals(state)` 返回含 `axes` 的映射。首次计算使用 `default=24.0` V，之后读取最近已完成的模型输出。首次采样前没有 `controller.duty`。模型输入已绑定控制器时，用户直接写这个输入会报错。

示例里的两个 Python 后端都能从传入的记忆重算。控制器和模型可以分别使用 `ac.MRDF(path)`。缺少配套精度声明时，需指定 `precision="float32"` 或 `"float64"`。内置后端管理原生实例，支持通过重放重试已丢弃的步骤。详见[完整示例](../../examples/newton_style/external_controller.py)、[MRDF 安装与运行](mrdf.md)和[四轴 MRDF 声明](actuation-design.md)。

## 分开调用驱动器与机械求解器

如需自动调度多个驱动器、预测运动或迭代试算，请参阅 [SolverCoupled 与预测器](coupled-stepping.md)。串行显式、Jacobi 与不动点迭代的时序见[驱动与机械系统如何交换数据](coupling-design.md)。

驱动器和机械系统分别调用 `step`。每个驱动器可按自己的步长走零步、一步或多步。需要独立保留驱动器历史或改变子步运动反馈时，使用 `motor.step(mechanical_state, control, motor_in, motor_out, dt=h)`，见[独立电机状态与运动预测](independent-stepping.md#独立电机状态与运动预测)。下面展示由仿真帧管理历史的调用方式。

```python
# 已经创建 model、solver、两个 State 和 control，servo 绑定在 joint 上
dof = model.joint_dof(joint)
control.set_position(servo, 0.08)

for actuator in model.actuators:
    actuator.step(state_in, state_out, control)

# 电机轴出力和传动后关节载荷的单位与数值可能不同
shaft = state_out.actuator(servo).effort
requested = control.joint_f[dof]
control.joint_f[dof] = 0.5 * requested  # 示例策略，只传递一半的关节载荷

result = solver.step(state_in, state_out, control)
if result.status is sim.StepStatus.ACCEPTED:
    state_in, state_out = state_out, state_in
```

| 读取位置 | 含义 |
| --- | --- |
| `state_in.actuator(servo)` | 上次接受的驱动器历史 |
| `state_out.actuator(servo)` | 执行器步结束后可读的候选状态，包括原始电机出力和电气信息。更改关节载荷不会反写电机读数 |
| `control.joint_f` | 各驱动最新出力和本轮保持出力经关节传动投影后的总和，按速度自由度排列。只在已绑定驱动通道上写入。机械步会再加入用户前馈，并对关节驱动总量限幅 |
| `control.site_f` | 安装点力映射后的广义载荷，按速度自由度排列，单独施加。无安装点传动时为空。世界坐标系中的端点力见 `state_out.actuator(lift).line.forces` |
| `state_out.drive_effort` | 机械步接受后，支持该读数的求解器报告的关节驱动出力，包含关节级限幅。安装点和外部载荷独立记录 |

- 每轮共用输入帧、输出缓冲区和控制对象。驱动的首次调用从已接受的状态开始，后续子步接续候选状态，运动反馈取自同一输入帧。`state_out.actuator(servo).time` 显示驱动累计时间。省略 `dt` 时各方使用自己的 `timestep`，独立调用的顺序与次数由用户决定。
- 同一驱动取最后一次出力，不同驱动的贡献相加。未更新的驱动保持最近一次已接受的端口出力，按当前构型重新投影。尚未运行过的驱动出力为零。
- `model.actuators` 遍历执行单元。配置兼容的 TYX 驱动器合并成一个批次，通过 `actuator.members` 访问各注册对象。需要不同步长时直接调用各注册对象。批次和单独调用共享各自的驱动历史。
- 子步之间可更新命令。最后一次驱动调用后可编辑载荷数组。新的成功子步会重建载荷，保留旧读数请用 `.copy()`。要放弃整轮候选，用 `control.clear_actuation()`。快照和 `State.read()` 始终读取已发布帧。
- `ACCEPTED` 同时发布机械状态和执行器历史。收到 `REJECTED` 后用原输入重新执行两个阶段，收到 `UNKNOWN` 后重置求解器。无需手动提交历史。
- 局部世界步进时，对每个执行单元传入 `worlds=keys`，再使用同一组选定世界调用 `solver.step_worlds(..., worlds=keys)`。只更新已接受世界的历史。

### 开环直流电机

在上例中替换注册与下发命令的部分，用 `open_loop.step(state_in, state_out, control)` 推进驱动器。此时调用方直接指定有符号占空比，通过 `state.actuator(open_loop)` 读取状态。

```python
# 在 finalize() 前注册
open_loop = builder.add_actuator(
    joint=joint,
    timestep=0.001,
    motor=DCMotor(kt=0.2, resistance=2.0, supply_voltage=24.0),
)

# 在创建 control 后、步进前下发命令
control.set_actuator(open_loop, duty=0.4)
```

静止起步、无额外限流时，端电压为 9.6 V，绕组电流为 4.8 A，电机轴力矩为 0.96 N·m。随着转速变化，电机会根据反电动势重新计算电流。

## 一个模型驱动多个机械端口

`joint=` 和 `transmission=` 保留单轴用法。对于共用泵压、供电或控制器状态的一整套设备，模型声明 `mechanical_ports`，使用者通过 `transmissions` 一次连接全部机械端口。

```python
drive = builder.add_actuator(
    model=drive_model,
    transmissions={
        "lift": ac.PointToPoint(base_pin, boom_pin, zero_length=0.50),
        "swing": ac.FixedGear(yaw, ratio=2),
    },
)
```

一次 `drive.step` 读齐各端口运动并统一求值。读 `state_out.actuator(drive).ports["lift"].effort` 获取缸推力，读 `.ports["swing"].effort` 获取轴力矩。共享压力等遥测仍在 `.outputs` 中。机械求解器继续单独调用。参见[多端口接线与 OpenModelica 示例](actuator-models.md#一个物理模型连接多个机械端口)。

## 复用 Actuator

`builder.add_actuator()` 每次都返回一个独立的 `Actuator`。可以直接传入组件，也可以把同一个 `Actuator` 复用到多个关节。注册不会修改原对象。下发命令和读取状态都使用注册返回的对象。每一帧的 `Actuator.State` 由仿真状态保存。

```python
from pathlib import Path
from phymeo import actuation as ac, sim

servo = ac.Actuator(
    sensor=ac.Encoder(),
    controller=ac.PD(kp=10, kd=0),
    model=ac.IdealMotor(),
    transmission=ac.FixedGear(ratio=3),
    limits=ac.EffortLimit(max_effort=2),
    power_supply=ac.IdealPowerSupply(),
    backend=ac.Host(),  # 也可以选 ac.NativeTYX("cuda:0") 或 ac.NativeTYX("cpu")
)

builder = sim.ModelBuilder(gravity=(0, 0, 0))
arm = builder.add_urdf(Path(sim.__file__).with_name("arm.urdf"))
builder.set_initial_state(arm, q=(0.1, 0), qd=(0, 0))
yaw = builder.lookup(arm, "joint", "yaw")
drive = builder.add_actuator(servo, joint=yaw, name="yaw_drive")
assert isinstance(drive, ac.Actuator) and drive is not servo

model = builder.finalize()
a, out, control = model.state(), model.state(), model.control()
control.set_actuator(drive, q=0.6)

with sim.solvers.SolverArticulation(model) as solver:
    drive.step(a, out, control, dt=0.001)
    receipt = solver.step(a, out, control, dt=0.001)
    if receipt.status is sim.StepStatus.ACCEPTED:
        a, out = out, a
        sample = a.actuator(drive)
        assert isinstance(sample, ac.Actuator.State)
        print(sample.effort, a.drive_effort[0])  # 2.0  6.0
```

例中目标角度在执行器侧。初始关节角为 0.1 rad，传动比为 3，编码器读到 0.3 rad。PD 请求 3 N·m，执行器限幅后为 2 N·m，关节收到 6 N·m。

## 模块边界

```text
phymeo/actuation/
├── actuator.py        Actuator、Actuator.State、机械绑定与组件调用
├── _control.py        内部控制器输入绑定、采样与输出保持
├── command.py         外部命令和组件间信号
├── signals.py         物理量类型与求值方式
├── command_interfaces/ 命令处理及按驱动子步计数的延迟
├── state.py           物理模型输出、电气量和安装点载荷样本
├── system.py          建模检查、索引映射、按世界求值与合并
├── sensors/           局部位置、速度及自定义命名测量
├── controllers/       PD、PID、外部控制器
├── models/            执行器物理模型
├── transmissions/     机械端口与关节间的双向映射
├── limits/            执行器侧限制及关节侧共用限幅函数
├── power/             单执行器的供能约束
└── backends/          模型计算适配、Capabilities 与原生后端描述
```

常用类型可直接从 `phymeo.actuation` 导入。

调用 `drive.capabilities` 查看这台驱动的步长、试算、回退、检查点与导数能力。使用外部控制器时，这里给出控制器与物理模型共同支持的能力。子步检查按每个组件在本次通信段中的实际调用次数进行。详见[后端能力声明](actuator-models.md#后端能力声明)。

| 子包与接口 | 输入、输出和职责 | 目前提供 |
| --- | --- | --- |
| [sensors.Sensor](../../src/phymeo/actuation/sensors/base.py) | `sample` 返回标量 `Measurement`。`signals(state)` 提供外部控制器的命名观测 | 理想 `Encoder` 及可覆写的 `signals` |
| [command_interfaces.CommandInterface](../../src/phymeo/actuation/command_interfaces/__init__.py) | 处理用户命令并返回候选历史 | `Delay` |
| [controllers.Controller](../../src/phymeo/actuation/controllers/base.py) | 从目标和测量值生成有明确物理含义的输出 | `PD`、`PID`、[ExternalController](../../src/phymeo/actuation/controllers/external.py) |
| [models.ActuatorModel](../../src/phymeo/actuation/models/base.py) | 从模型输入和真实运动计算请求出力 | `IdealMotor`、TYX `DCMotor`、`ExternalModel`，保留 `Effort` 别名 |
| [transmissions.Transmission](../../src/phymeo/actuation/transmissions/base.py) | `position_jacobian(q)` 返回执行器位移和雅可比行 | `Direct`、`FixedGear`、多关节 `FixedTransmission` |
| [limits.Limit](../../src/phymeo/actuation/limits/base.py) | 限制理想驱动出力或电机的输入占空比 | `EffortLimit`、TYX `EffortSpeedLimit` 和 `CurrentDutyLimit` |
| [power.PowerSupply](../../src/phymeo/actuation/power/base.py) | `apply` 根据供能条件调整模型输入，保持信号类型，返回 `CommandOutput` | `IdealPowerSupply` |
| [backends.Backend](../../src/phymeo/actuation/backends/base.py) | 单端口或多端口联合求值，同构单轴驱动链可批量执行 | 同步 Python `Host`、`NativeTYX` |

场景相机、IMU 和接触观测仍在 `phymeo.sensors`。规划和逆运动学仍在 `phymeo.control`。机械求解器负责动力学、关节约束、接触和刚柔耦合。执行器的 `Host` 后端可以与不同的机械求解器组合。

## 每个同步步的数据流

下图为常规出力路径。`NativeTYX` 对跟随模型步的内置控制链批量执行。指定独立控制周期时，到期的 PD/PID 按实例调用已有 TYX 控制内核，电机仍可批量执行。在直流电机路径上，`CurrentDutyLimit` 位于电压转换和电机模型之前，控制器可指定 `output=Signal.DUTY`，兼容旧参数 `output_space="duty"`。无控制器时直接调用 `control.set_actuator(handle, duty=...)`。内置电气量保留 `.electrical` 读法，统一读回使用 `state.actuator(handle).outputs`。

```text
已接受的 q、q̇ ─► Transmission ─► 真实 x、v ──────────────────────┐
                         │             │                      │
                         │             ▼                      │
                         │          Sensor                    │
                         │             │ 测量值                │
                         │             ▼                      │
                         │       Controller ◄── Control       │
                         │             │ 模型输入              │
                         │             ▼                      │
                         │         PowerSupply ◄──────────────┤
                         │             ▼                      │
                         │      Backend.evaluate(model) ◄─────┤
                         │             ▼                      │
                         │           Limits ◄─────────────────┘
                         ▼             │
                        Jᵀ ◄──────────┘
                         ▼
                 关节驱动与安装点载荷分别累加
                         ▼
                 驱动限幅、机械积分与提交
```

1. `finalize()` 分别解析 Q、V 和驱动通道索引，支持浮动基座偏移和驱动重排。它检查模型、后端和控制信号兼容性，以 `dt=0` 初始化反馈。PD 默认目标取初始测量位置。
2. 每个机械输入帧按需计算传动的 `x(q)` 和 `J = ∂x/∂q`。系统使用同一行雅可比计算 `v = J q̇` 和 `τ = Jᵀ f`，理想传动满足 `τᵀ q̇ = f v`。
3. 外部模型可以直接使用 `sensor.<名称>`。控制器和物理模型在同一次计算中共享这份实测值。`motion` 由传动提供，可以采用耦合算法预测的运动。省略控制器时，用户直接发模型命令，例如 `control.set_actuator(drive, effort=1.0)`。旋转使用 rad、rad/s、N·m，平移使用 m、m/s、N。
4. 执行器侧约束支持一个 `Limit` 或多个限制组成的元组。传动结果在 `control.joint_f` 和 `control.site_f` 中分开累加，用户持有的命令保持不变。机械后端对关节驱动总和限幅，支持外载的后端单独处理外载。
5. 机械步接受后，`State` 同时发布各组件记忆。明确拒步会丢弃候选值，结果未知时依照求解器契约复位。`SolverHostWorlds` 只提交成功的世界。`Control.clear()` 恢复命令默认值，求解器复位负责恢复记忆。已接受帧的恢复条件见[各层的回退能力](independent-stepping.md#各层的回退能力)。

单端口的 `state.actuator(handle)` 中的 `position` 和 `velocity` 是步首物理输入，`measured_position` 和 `measured_velocity` 是对应测量值。`requested_effort` 和 `effort` 分别为执行器限幅前后的出力，关节驱动量读 `state.drive_effort`，安装点的作用力读 `state.actuator(handle).line.forces`。步末的 `sensor_memory`、`controller_memory`、`power_memory` 和 `memory` 分别属于传感器、控制器、供能和物理模型。

## 扩展与兼容

- 组件配置使用冻结 dataclass。参数使用标量、元组或嵌套冻结配置，以便计算模型指纹。新命令继承 `ActuatorCommand` 并声明有限实数字段。控制器的 `output_type` 应与模型的 `initial_command` 返回类型一致。
- 有状态组件通过 `initial_memory()` 声明定长浮点元组。每次计算只返回候选值，避免在配置或外部实例中提前累积状态。[组合测试](../../tests/sim_v1/test_actuation.py) 展示自定义信号、带记忆的组件、变雅可比传动和替换后端的方法。
- `builder.add_actuator(ac.PD(10), joint=yaw)` 会组合 PD 和理想执行器。多关节传动可以使用 `ac.FixedTransmission((j1, j2), (r1, r2))`，已指定关节时省略注册的 `joint` 参数。一个传动对应一个标量机械端口。关节传动要求关节位于同一世界且有驱动通道。该通道旧式 `kp` 和 `kd` 需为零，以免重复控制。安装点传动使用同一世界的 `Site`，可以对被动关节施力。
- [controllers/bounded_pd.py](../../src/phymeo/actuation/controllers/bounded_pd.py) 保留依赖质量矩阵的隐式有界 PD，由机械求解器安排调用。[backends/mjcf.py](../../src/phymeo/actuation/backends/mjcf.py) 保存原生 MJCF 执行器描述。导入器负责解析，原有 PD 的公共导入路径保留。
- 驱动器按用户调用次数显式求值。供能接口只处理单个执行器的输入。多端口模型可在内部共享液压或供电状态。跨独立执行器的共享供能与设备常驻执行仍待实现。未接入的常驻设备、后台异步执行、图执行和原生交互入口会拒绝带显式执行器的模型。
