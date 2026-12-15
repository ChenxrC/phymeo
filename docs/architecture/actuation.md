# PhyMeo 执行器架构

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
from phymeo.actuation import ActuationSystem, CurrentDutyLimit, DCMotor, FixedGear, PID, Signal
from phymeo.sim.solvers import SolverPhyCore

builder = sim.ModelBuilder(gravity=(0, 0, 0))
robot = builder.add_urdf(Path(sim.__file__).with_name("arm.urdf"))
joint = builder.lookup(robot, "joint", "yaw")
servo = builder.add_actuator(
    joint=joint,
    controller=PID(kp=1.0, ki=0.4, kd=0.08, integral_max=0.035, output=Signal.DUTY),
    motor=DCMotor(kt=0.2, resistance=2.0, supply_voltage=24),
    transmission=FixedGear(ratio=8),
    limits=CurrentDutyLimit(max_current=4, max_duty=0.85),
)

model = builder.finalize()
state_in, state_out = model.state(), model.state()
control = model.control()
actuation = ActuationSystem(model)
dt = 0.001

with SolverPhyCore(model, timestep=dt) as solver:
    control.set_position(servo, 0.08)
    for step in range(100):
        actuation.step(state_in, control, dt=dt)
        result = solver.step(state_in, state_out, control, dt=dt)
        if result.status is not sim.StepStatus.ACCEPTED:
            raise RuntimeError(result.reason)
        actuation.commit()
        state_in, state_out = state_out, state_in

    sample = state_in.actuator(servo)
    joint_torque = solver.observe_joint_effort(state_in, joint).drive
    print(sample.electrical.motor_current, sample.effort, joint_torque)
```

注册返回的 `servo` 是整套关节驱动的句柄。组件式注册时，PD 或 PID 配直流电机默认输出占空比，内置电机跟随模型设备。示例中的 PID 增益作用于电机轴侧误差。只给 `controller` 表示理想出力，只给 `motor=DCMotor(...)` 表示开环占空比控制。

`model.joint_target_mode(joint)` 按关节的驱动通道和增益报告机械侧目标模式，外接伺服通常为 `sim.JointTargetMode.EFFORT`。用户给的是位置目标，PID 给电机的是占空比，求解器收到的是力矩。这三个量分别属于命令、控制器输出和机械接口。

可选 `command_interface=Delay(steps=2)` 将命令推迟两个已接受步，启动时用复位默认命令填充。延迟历史随帧提交和复位。默认 `effort_mode=EffortMode.EXPLICIT`，隐式执行器策略暂未接入，选择后在构建阶段报错。

| 调用 | 输入含义 |
| --- | --- |
| `control.set_position(servo, 0.08, velocity=0.0)` | 单关节固定传动的关节侧目标，示例自动换算为电机侧 0.64 rad。速度同样乘传动比，前馈保持控制器输出单位。 |
| `control.set_actuator(servo, q=0.64)` | 直接更新执行器侧目标。多关节传动和非线性传动使用此接口。 |
| `control.set_actuator(open_loop, duty=0.4)` | 无控制器的直流电机，直接输入占空比。 |
| `control.set_actuator(ideal, effort=1.0)` | 无控制器的理想驱动，直接输入力或力矩。 |

命令保持到下次修改。显式步进时，先设置命令，再用相同的输入帧、控制对象和步长调用两次 `step`。求解器复用已计算的电机结果，接受时与机械状态原子发布。`actuation.commit()` 确认该帧并允许下一步，积分只计算一次。求解前若要修改已准备的命令，先调用 `actuation.discard()`。

- `result.accepted` 是逐世界布尔元组，判断整步成功请用 `result.status is sim.StepStatus.ACCEPTED`。
- `REJECTED` 自动释放本次候选值。保留输入帧，更正命令或步长后重新准备。`UNKNOWN` 需要重置求解器并使用新的缓冲区。
- 保留原有自动模式时可同时省略 `actuation.step` 与 `actuation.commit`。`SolverHostWorlds.step_worlds` 自行管理部分世界的提交，仅使用自动模式。

### 开环直流电机

在上例中替换注册与下发命令的部分，保留两次步进和提交逻辑。此时调用方直接指定有符号占空比，读取状态时也使用 `open_loop` 句柄。

```python
# 在 finalize() 前注册
open_loop = builder.add_actuator(
    joint=joint,
    motor=DCMotor(kt=0.2, resistance=2.0, supply_voltage=24.0),
)

# 在创建 control 后、步进前下发命令
control.set_actuator(open_loop, duty=0.4)
```

静止起步、无额外限流时，端电压为 9.6 V，绕组电流为 4.8 A，电机轴力矩为 0.96 N·m。随着转速变化，电机会根据反电动势重新计算电流。

## 可复用配置

`Actuator` 是可复用的冻结配置。`ModelBuilder.add_actuator` 把它绑定到具体关节并返回 `ActuatorHandle`。同一份配置可绑定多次，命令和运行历史按句柄隔离。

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
drive = builder.add_actuator(joint=yaw, actuator=servo, name="yaw_drive")

model = builder.finalize()
a, out, control = model.state(), model.state(), model.control()
control.set_actuator(drive, q=0.6)

with sim.solvers.SolverArticulation(model) as solver:
    receipt = solver.step(a, out, control, dt=0.001)
    if receipt.status is sim.StepStatus.ACCEPTED:
        a, out = out, a
        sample = a.actuator(drive)
        print(sample.effort, a.drive_effort[0])  # 2.0  6.0
```

例中目标角度在执行器侧。初始关节角为 0.1 rad，传动比为 3，编码器读到 0.3 rad。PD 请求 3 N·m，执行器限幅后为 2 N·m，关节收到 6 N·m。

## 模块边界

```text
phymeo/actuation/
├── actuator.py        Actuator 配置、ActuatorHandle 绑定与组件调用
├── command.py         外部命令和组件间信号
├── signals.py         物理量类型与求值方式
├── command_interfaces/ 命令处理及按接受步计数的延迟
├── state.py           每帧样本、候选记忆和模型输出
├── system.py          建模检查、索引映射、按世界求值与合并
├── sensors/           局部位置与速度反馈
├── controllers/       反馈控制律和既有 PD 求解函数
├── models/            执行器物理模型
├── transmissions/     机械端口与关节间的双向映射
├── limits/            执行器侧限制及关节侧共用限幅函数
├── power/             单执行器的供能约束
└── backends/          模型计算适配和原生后端描述
```

常用类型可直接从 `phymeo.actuation` 导入。

| 子包与接口 | 输入、输出和职责 | 目前提供 |
| --- | --- | --- |
| [sensors.Sensor](../../src/phymeo/actuation/sensors/base.py) | `sample` 从真实运动计算控制器反馈，返回 `Measurement` | 理想 `Encoder` |
| [command_interfaces.CommandInterface](../../src/phymeo/actuation/command_interfaces/__init__.py) | 处理用户命令并返回候选历史 | `Delay` |
| [controllers.Controller](../../src/phymeo/actuation/controllers/base.py) | 从目标和测量值生成有明确物理含义的输出 | `PD`、`PID`，外部模型的标量控制可由 Host 执行 |
| [models.ActuatorModel](../../src/phymeo/actuation/models/base.py) | 从模型输入和真实运动计算请求出力 | `IdealMotor`、TYX `DCMotor`、`ExternalModel`，保留 `Effort` 别名 |
| [transmissions.Transmission](../../src/phymeo/actuation/transmissions/base.py) | `position_jacobian(q)` 返回执行器位移和雅可比行 | `Direct`、`FixedGear`、多关节 `FixedTransmission` |
| [limits.Limit](../../src/phymeo/actuation/limits/base.py) | 限制理想驱动出力或电机的输入占空比 | `EffortLimit`、TYX `EffortSpeedLimit` 和 `CurrentDutyLimit` |
| [power.PowerSupply](../../src/phymeo/actuation/power/base.py) | `apply` 根据供能条件调整模型输入，保持信号类型，返回 `CommandOutput` | `IdealPowerSupply` |
| [backends.Backend](../../src/phymeo/actuation/backends/base.py) | 支持按模型标量求值，以及按同构驱动链批量执行 | 同步 Python `Host`、`NativeTYX` |

场景相机、IMU 和接触观测仍在 `phymeo.sensors`。规划和逆运动学仍在 `phymeo.control`。机械求解器负责动力学、关节约束、接触和刚柔耦合。执行器的 `Host` 后端可以与不同的机械求解器组合。

## 每个同步步的数据流

下图为常规出力路径。`NativeTYX` 会批量执行相同结构的控制、限幅和模型计算。在直流电机路径上，`CurrentDutyLimit` 位于电压转换和电机模型之前，控制器可指定 `output=Signal.DUTY`，兼容旧参数 `output_space="duty"`。无控制器时直接调用 `control.set_actuator(handle, duty=...)`。内置电气量保留 `.electrical` 读法，统一读回使用 `state.actuator(handle).outputs`。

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
                 关节前馈与各执行器贡献累加
                         ▼
                 机械求解器、关节限幅与提交
```

1. `finalize()` 分别解析 Q、V 和驱动通道索引，支持浮动基座偏移和驱动重排。它检查模型、后端和控制信号兼容性，以 `dt=0` 初始化反馈。PD 默认目标取初始测量位置。
2. 在每个同步步开始时，传动计算 `x(q)` 和 `J = ∂x/∂q`。系统使用同一行雅可比计算 `v = J q̇` 和 `τ = Jᵀ f`，理想传动满足 `τᵀ q̇ = f v`。
3. 只有控制器使用传感器读数。模型、供能与限制使用真实执行器位置和速度。省略控制器时，用户直接发模型命令，例如 `control.set_actuator(drive, effort=1.0)`。旋转使用 rad、rad/s、N·m，平移使用 m、m/s、N。
4. 执行器侧约束支持一个 `Limit` 或多个限制组成的元组。映射后的广义力叠加到临时控制包，用户持有的命令保持不变。机械后端对关节驱动总和限幅，支持外载的后端单独处理外载。
5. 机械步接受后，`State` 同时发布各组件记忆。明确拒步会丢弃候选值，结果未知时依照求解器契约复位。`SolverHostWorlds` 只提交成功的世界。`Control.clear()` 恢复命令默认值，求解器复位负责恢复记忆。

`state.actuator(handle)` 中的 `position` 和 `velocity` 是步首物理输入，`measured_position` 和 `measured_velocity` 是对应测量值。`requested_effort` 和 `effort` 分别为执行器限幅前后的出力，关节合力读 `state.drive_effort`。步末的 `sensor_memory`、`controller_memory`、`power_memory` 和 `memory` 分别属于传感器、控制器、供能和物理模型。

## 扩展与兼容

- 组件配置使用冻结 dataclass。参数使用标量、元组或嵌套冻结配置，以便计算模型指纹。新命令继承 `ActuatorCommand` 并声明有限实数字段。控制器的 `output_type` 应与模型的 `initial_command` 返回类型一致。
- 有状态组件通过 `initial_memory()` 声明定长浮点元组。每次计算只返回候选值，避免在配置或外部实例中提前累积状态。[组合测试](../../tests/sim_v1/test_actuation.py) 展示自定义信号、带记忆的组件、变雅可比传动和替换后端的方法。
- `builder.add_actuator(ac.PD(10), joint=yaw)` 会组合 PD 和理想执行器。多关节传动可以使用 `ac.FixedTransmission((j1, j2), (r1, r2))`，已指定关节时省略注册的 `joint` 参数。每个执行器有一个标量机械端口，关节必须位于同一世界且有驱动通道。该通道旧式 `kp` 和 `kd` 需为零，以免重复控制。
- [controllers/bounded_pd.py](../../src/phymeo/actuation/controllers/bounded_pd.py) 保留依赖质量矩阵的隐式有界 PD，由机械求解器安排调用。[backends/mjcf.py](../../src/phymeo/actuation/backends/mjcf.py) 保存原生 MJCF 执行器描述。导入器负责解析，原有 PD 的公共导入路径保留。
- 当前每个公共同步步求值一次。供能接口只处理单个执行器的输入。共享电源、液压模型、外部联合仿真和设备常驻执行仍待实现。未接入的常驻设备、异步、图执行和原生交互入口会拒绝带显式执行器的模型。
