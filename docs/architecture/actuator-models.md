# PhyMeo 执行器模型架构与接入指南

`builder.add_actuator()` 是驱动注册入口。内置和外部控制器通过 `controller=` 组合，`InputPort.source` 声明来源。见[双轴控制示例](../../examples/newton_style/external_controller.py)与[公用驱动架构设计](actuation-design.md)。

**设计决策**　内置模型和外部模型分开实现，共用物理类型、端口定义、挂接入口和步进规则。用户可以提供一个全新的驱动类型。框架根据端口和运行能力判断它能否接入。

**实现状态**　2026-12-17。支持单端口和命名多端口、内置模型和可重放的外部适配器。`FMI.restartable` 提供可选的 FMI 2.0 Co-Simulation 参考实现。[内置 MRDF 后端](mrdf.md)支持 MWS 单精度和双精度模型。其他格式和自定义 DLL 可通过 `FileAdapter` 接入。步进约定见[公共同步求解](public-solver-path.md)，内置模型见[执行器与传动](actuation.md)。

| 要做的改动 | 先看哪里 |
| --- | --- |
| 给内置电机增加物理方程、状态或限幅 | [代码入口](#1-当前实现与修改入口) · [验收](#7-开发顺序与验收) |
| 一个模型驱动多根轴或多只油缸 | [命名机械端口](#一个物理模型连接多个机械端口) · [运行 OpenModelica 示例](#运行-openmodelica-示例) |
| 接入 FMU、DLL 或用户定义的黑盒 | [端口定义](#3-类型模型描述与端口) · [电机示例](#电压输入的外部直流电机) · [兼容性检查](#5-构建和兼容性检查) |
| 更换电机、液压缸或整套伺服系统 | [模块边界](#2-目标架构与模块边界) · [组件归属](#接入范围决定组件归属) |
| 处理拒步、重置、多个实例或并行世界 | [状态恢复](#6-步进拒步与外部状态恢复) · [验收](#7-开发顺序与验收) |

## 1. 当前实现与修改入口

| 现有代码 | 职责和边界 |
| --- | --- |
| [ModelBuilder.add_actuator](../../src/phymeo/sim/_builder.py) · [Actuator 与 Actuator.State](../../src/phymeo/actuation/actuator.py) | 组合控制器、模型、传感器、传动、限制、供能和后端。同一个 `Actuator` 可多次注册，每次返回独立的 `Actuator`。 |
| [ActuatorModel](../../src/phymeo/actuation/models/base.py) · [IdealMotor](../../src/phymeo/actuation/models/ideal_motor.py) · [DCMotor](../../src/phymeo/actuation/models/dc_motor.py) | 模型配置冻结。`initial_command` 定义输入，`initial_memory` 声明初始记忆。标量模型用 `compute` 返回候选输出，直流电机由 TYX 批量计算。 |
| [命令](../../src/phymeo/actuation/command.py) · [Control 与 State](../../src/phymeo/sim/_buffers.py) | 已有 `PDCommand`、`DutyCommand`、`EffortCommand`。`set_position` 支持单关节固定传动，`set_actuator` 接收执行器侧输入。 |
| [Transmission](../../src/phymeo/actuation/transmissions/base.py) · [坐标解析](../../src/phymeo/actuation/transmissions/coordinates.py) | 每个机械端口分别连接一个传动，可以映射到同一世界的多个关节或安装点。同一驱动通道的内置 PD 增益需为零。 |
| [Backend](../../src/phymeo/actuation/backends/base.py) · [NativeTYX](../../src/phymeo/actuation/backends/native_tyx.py) | `Host` 执行单端口或命名多端口模型，`NativeTYX` 校验可用组合并批量求值。现有 TYX 路径仅支持固定理想供能。 |
| [Actuator.step 与内部执行计划](../../src/phymeo/actuation/system.py) · [FramePublisher](../../src/phymeo/sim/_publication.py) | 前者编译绑定和批次、计算候选值，后者将已接受的机械状态与执行器记忆一起发布。 |

### 可运行基线 · 内置直流电机

在已配置 TYX 的 PhyMeo 环境运行。示例使用仓库自带的机械臂，验证静止起步时的电流、轴力矩和关节力矩。完整的 PID 闭环与显式步进见 [dc_servo.py](../../examples/newton_style/dc_servo.py)。

```python
from pathlib import Path
from phymeo import actuation as ac, sim

builder = sim.ModelBuilder(gravity=(0, 0, 0))
arm = builder.add_urdf(Path(sim.__file__).with_name("arm.urdf"))
yaw = builder.lookup(arm, "joint", "yaw")
drive = builder.add_actuator(
    joint=yaw,
    motor=ac.DCMotor(kt=0.2, resistance=2.0, supply_voltage=24.0),
    transmission=ac.FixedGear(ratio=8.0),
)
model = builder.finalize(device="cpu")
a, out, control = model.state(), model.state(), model.control()
control.set_actuator(drive, duty=0.4)

with sim.solvers.SolverArticulation(model) as solver:
    drive.step(a, out, control, dt=0.001)
    receipt = solver.step(a, out, control, dt=0.001)
    if receipt.status is not sim.StepStatus.ACCEPTED:
        raise RuntimeError(receipt.reason)
    sample = out.actuator(drive)
    print(sample.electrical.motor_current, sample.effort, out.drive_effort[0])
```

预期约为 **4.8 A、0.96 N·m、7.68 N·m**。此例显式调用 `drive.step` 和 `solver.step`，单臂的 `yaw` 对应第一个速度自由度。占空比 0.4 产生 9.6 V 端电压，电阻 2 Ω。理想 8 倍减速把轴力矩放大 8 倍。

## 2. 目标架构与模块边界

下图展示目标架构。内置模型已有 `IdealMotor` 和 `DCMotor`，控制器已有 PD、PID 和 `ExternalController`，命令接口已有 `Delay`。FOC、串级控制、神经网络、共享电源和隐式驱动力仍在规划中。`BuiltinModel` 是内置实现的分类，实际模型直接继承 `ActuatorModel`。

```text
PhyMeo
├── Simulation
│   ├── ModelBuilder                       add_actuator、finalize
│   ├── Model / State / Control            逻辑实例、已接受状态、用户命令
│   └── JointTargetMode                     按已有通道和增益读取关节驱动模式
├── Actuation
│   ├── Actuator                            组件组合与机械绑定
│   │   └── State                           每帧的出力、观测与记忆
│   │       └── ports[name]                 端口运动、出力与安装点载荷
│   ├── Actuator.step                       驱动器步进与载荷投影
│   ├── CommandInterface                    延迟、采样保持、滤波
│   ├── Controller                          PD、PID、自定义控制器、ExternalController
│   ├── Signals / Ports                     物理量、输入来源和端口映射
│   ├── ActuatorModel                       统一物理接口
│   │   ├── BuiltinModel
│   │   │   ├── Ideal                       IdealMotor、IdealForce
│   │   │   ├── Electrical                  DCMotor、PMSM、BLDCMotor、InductionMotor
│   │   │   ├── Hydraulic                   HydraulicCylinder、HydraulicMotor
│   │   │   ├── Pneumatic                   PneumaticCylinder、PneumaticMotor
│   │   │   └── Composite                   ServoSystem、ElectroHydraulicActuator
│   │   └── ExternalModel                   用户类型、物理端口与后端绑定
│   ├── Transmission                        每个端口独立映射运动和出力
│   ├── Sensor / Limits / PowerSupply       测量、信号限幅与供能
│   └── EffortMode                          显式或隐式求值策略
├── 公共模型接入能力
│   ├── ModelDescriptor / ModelRegistry     类型、版本与端口
│   ├── Capabilities                        当前后端可提供的操作
│   ├── RotationalPort / TranslationalPort  命名或单轴机械端口
│   ├── InputPort / OutputPort / PortMapping
│   └── Backend                             控制器和驱动模型分别选择实现与资源
├── Coupling                                交换算法、预测、插值与迭代
└── Solvers                                 SolverCoupled、机械求解器
```

**先确定机械边界，再选模型实现。** 若 FMU 已包含控制器和减速器，并从输出轴返回力矩，PhyMeo 只需连接输出轴。再次叠加 PID 或减速比会改变物理结果。

| 设计问题 | 由谁描述 | 例子 |
| --- | --- | --- |
| 用户希望控制什么 | `Control` 和目标接收端 | 关节位置、执行器侧速度、阀开度 |
| 控制器输出什么 | 命令类型和端口 | `effort`、`duty`、`voltage`，不同单位需要不同的增益 |
| 装置属于哪一类 | `type_id` | `electrical.dc_motor`、`hydraulic.cylinder`、`acme.artificial_muscle` |
| 谁提供物理实现 | `ActuatorModel` 的实现 | 内置方程、外部黑盒 |
| 通过什么方式执行 | `Backend` 或接入适配器 | Host、NativeTYX、FMI、MRDF、CustomDLL |
| 如何计算驱动力 | `EffortMode` | 首期显式计算，隐式模式需要单独声明支持 |

关节内置驱动走 `set_drive` 和 `set_joint_targets`。外接执行器使用 `add_actuator` 返回的 `Actuator` 接收命令和查询状态。电压、压力、占空比等信号由装置声明，关节模式可以保持稳定。一个电机带多个关节时，命令发往执行器，传动负责分配广义力。

### 当前代码落点

公开类型统一从 `phymeo.actuation` 导入。下列文件负责接口声明与适配。

```text
src/phymeo/actuation/
├── signals.py                     Signal、EffortMode
├── command_interfaces/            CommandInterface、Delay
├── models/
│   ├── base.py                    保留 ActuatorModel
│   ├── ideal_motor.py、dc_motor.py  保留现有内置实现
│   ├── descriptor.py              模型描述、端口、单位、不可变映射
│   ├── registry.py                按类型和版本登记描述
│   └── external/
│       └── model.py               ExternalModel 的命令装配与遥测读回
└── backends/
    ├── base.py、native_tyx.py       求值接口与能力声明
    └── external/                  ExternalBackend、FileAdapter 与文件绑定
```

当电源、传动或其他物理域复用这些接口时，再把通用描述和适配器下沉到公共模块，保留原导入路径。现有 [coupling/ports.py](../../src/phymeo/coupling/ports.py) 描述世界点运动和冲量响应，模型变量映射应独立定义。

## 3. 类型、模型描述与端口

同一个 `electrical.dc_motor` 可以接受占空比、电压或速度目标。接入时先检查实际输入和输出，再决定能否沿用原控制器。增加用户类型时，无需修改全局枚举或给每个后端派生一个电机类。

### ModelDescriptor 的最小字段

| 字段 | 含义与约束 |
| --- | --- |
| `type_id`、`version` | 物理类型和接口版本。实例名称在 `ExternalModel` 或注册时指定，绑定名在所属世界内唯一。 |
| `mechanical_port` 或 `mechanical_ports` | 前者描述单个标量端口，后者按名称声明一个或多个旋转、平移端口。两者互斥。 |
| `inputs`、`outputs` | 输入和输出分别映射到 `InputPort`、`OutputPort`。`unit` 与 `shape` 都可省略。信号可为标量或一维定长向量。每个机械端口须声明一个标量出力，所有声明的输出都必须返回。 |
| `ExternalModel.fixed_dt` | 可选固定调用周期，自动成为该执行器的 `timestep`。每次求值前检查。外部状态通过 `initial_memory()` 与 `ExternalResult.memory` 往返。 |
| `ExternalModel.backend` | 实现 `ExternalBackend` 或使用带显式适配器的文件绑定。若资源内容可能变化，应将版本或摘要作为适配器的冻结字段纳入模型指纹。 |

每个 `ModelRegistry()` 单独保存模板。调用 `registry.register(descriptor)` 按 `(type_id, version)` 登记，同键异义会报错。用 `registry.create(type_id, version="1", backend=adapter)` 创建模型。也可以直接声明 `ExternalModel`。最终绑定的描述用 `model.actuation.descriptor(drive)` 查询。

### 机械端口与信号方向

方向以执行器模型为参照。首期采用机械系统提供运动、执行器返回出力的双向耦合。

| 机械端口 | 来自机械系统 | 返回机械系统 | 正功率约定 |
| --- | --- | --- | --- |
| `RotationalPort` | 角度 rad、角速度 rad/s | 力矩 N·m | 轴力矩乘角速度为正时，执行器向机械系统做功 |
| `TranslationalPort` | 位移 m、速度 m/s | 力 N | 推力乘速度为正时，执行器向机械系统做功 |

模型可以只消费所需的运动量，例如只读取轴速。命令、运动反馈和遥测分开声明。`target_position` 指期望位置，`position` 指真实位置。`motor_current` 是绕组电流，`supply_current` 是供电电流，两者不能互换。

`PortMapping` 冻结语义名与外部变量的对应关系。`position`、`velocity` 默认读取运动，模型运动可用 `at=0.5` 指定步内中点。其余输入省略 `source` 时可以自动匹配唯一兼容的控制输出。显式写 `source="command"` 会把该字段留给用户。模型可指定 `controller.<名称>`，控制器可指定 `model.<名称>`。两者均可指定 `sensor.<名称>` 和 `time`，后者用 `unit="s"` 读取该组件当前步的起始时间。角度、转速、长度、压力等支持[单位表](../../src/phymeo/actuation/models/descriptor.py)中的线性换算，`sign=-1` 反向。内部值采用 SI，定长向量逐项换算。偏置、非线性变换和矩阵布局由适配器处理。

理想传动使用同一行雅可比计算速度和广义力。设执行器位移为 `x(q)`，则 `J = ∂x/∂q`、`v = J q̇`、`τ = Jᵀ f`。可用 `τᵀ q̇ = f v` 检查方向和比例。液压缸连接转动关节时，由几何传动根据缸长变化投影推力，不能直接把 N 写进 N·m 通道。

### 信号单位与形状

在 `ExternalModel` 或 `ExternalController` 中，通常只要指定文件里的变量名和数据来源。以 [RobotR3](actuation-design.md#自带轨迹与控制器的六轴驱动) 的法兰转速为例，下面两种写法绑定到同一组文件变量。第二种还要求设备必须提供六路。

```python
from phymeo import actuation as ac

speed = ac.InputPort("flangeSpeed", source="sensor.flange_speed")

speed_with_checks = ac.InputPort(
    "flangeSpeed", source="sensor.flange_speed", unit="rad/s", shape=(6,),
)
```

| 框架能获得的信息 | 处理方式 |
| --- | --- |
| 显式声明 | `unit` 表示外部变量的实际单位。覆盖不同的文件标注会发出警告，物理量仍需兼容。`shape=()` 强制标量，`shape=(1,)` 表示单元素向量，长度与文件不符会报错。 |
| 适配器或文件 | 先查询后端。FMU 和 MRDF 默认从 `modelDescription.xml` 读取实数输入输出及其单位。`flangeSpeed1…6`、`duty[1]…[10]` 按数字顺序分组，保留原始变量名。单写 `duty[2]` 只取第二路。 |
| 连接和默认值 | 向量默认值可确定长度。模型和外部控制器绑定时，已知一端的向量长度可以补齐另一端。自定义信号也可继承对端已知的单位。源头不唯一时要写 `source`。 |
| 标准物理量 | 文件未注明单位时，默认按信号和机械端口选用 SI 单位。旋转轴速度用 `rad/s`，液压缸活塞速度用 `m/s`，`bus_voltage` 用 `V`。 |

没有长度线索时按标量处理。Python 传感器若只在运行时返回向量，且接收端没有其他长度信息，请声明 `shape`。物理模型的自定义量若仍无法判断单位，`finalize()` 会提示补充。无量纲量可写 `unit="1"`。控制器的自定义通道缺少单位信息时，沿用无量纲默认值。

自动分组要求从 1 开始连续编号，各通道单位一致。遇到缺号、混合单位或两套编号时，逐项绑定或由适配器整理。自定义 DLL 和逻辑别名可实现 `FileAdapter.port_metadata(self, resource)`，返回例如 `{"inputs": {"u[1]": "V", "u[2]": "V"}, "outputs": {"T": "N*m"}}`。单位未知可填 `None`。方法返回 `None` 时沿用文件解析，返回 `{}` 时跳过文件解析。解析元数据不会执行外部库，实际运行仍需相应的适配器。

### 一个物理模型连接多个机械端口

一套共享泵压的液压系统可以同时驱动液压缸和回转马达。模型作者定义端口名和物理量，机械模型的使用者只需给每个端口选传动。这里的 `lift`、`swing` 都由示例定义，可以换成任意不含点号的名称。

```text
             Control 中的阀命令 + 已接受的共享压力
                              ↓
两个安装点 ── 缸行程与速度 ──→  一个物理模型  ←── 轴速 ── 齿轮与关节
两个安装点 ←── 轴向推力 ────  一次联合求值  ──── 力矩 → 齿轮与关节
                              ↓
             一份候选记忆 + 两个端口状态 + 遥测
```

**模型作者**将物理类型、端口和外部变量对应起来。公开名称中点号左侧为机械端口，右侧为信号。`InputPort` 与 `OutputPort` 的参数保留 FMU 的原始变量名，包含点号也不拆分。每个端口恰好返回一个 `effort`，平移和旋转端也可以分别写 `force` 和 `torque`。运动反馈按需声明。

```python
from phymeo import actuation as ac, sim

drive_model = ac.ExternalModel(
    type_id="demo.shared_hydraulic_drive",
    backend=ac.FMI.restartable(fmu, state={"pressure": "initialPressure"}),
    mechanical_ports={
        "lift": ac.TranslationalPort(),
        "swing": ac.RotationalPort(),
    },
    inputs={
        "lift_valve": ac.InputPort("liftValve", signal=ac.Signal.VALVE_OPENING),
        "swing_valve": ac.InputPort("turnValve", signal=ac.Signal.VALVE_OPENING),
        "lift.position": ac.InputPort("rodPosition"),
        "lift.velocity": ac.InputPort("rodSpeed"),
        "swing.velocity": ac.InputPort("shaftSpeed"),
    },
    outputs={
        "lift.force": ac.OutputPort("rodForce"),
        "swing.torque": ac.OutputPort("shaftTorque"),
        "pump_pressure": ac.OutputPort("pressure", signal=ac.Signal.PRESSURE),
    },
)
```

**机械模型的使用者**拿到模型后按名字接线。这里 `a`、`b` 为两个已注册的安装点，`yaw` 为机械臂的转动关节。所有端口必须在同一世界。一个端口可以通过差动传动连接多个关节，多个端口也可以共同作用于一个关节。

```python
drive = builder.add_actuator(
    model=drive_model,
    transmissions={
        "lift": ac.PointToPoint(a, b, zero_length=0.50),
        "swing": ac.FixedGear(yaw, ratio=2),
    },
)
model = builder.finalize()
state_in, state_out, control = model.state(), model.state(), model.control()
control.set_actuator(drive, lift_valve=0.6, swing_valve=0.4)

with sim.solvers.SolverArticulation(model) as solver:
    drive.step(state_in, state_out, control, dt=0.001)
    sample = state_out.actuator(drive)
    print(sample.ports["lift"].effort, sample.ports["lift"].line.forces)
    print(sample.ports["swing"].velocity, sample.ports["swing"].effort)
    print(sample.outputs["pump_pressure"])
    print(control.joint_f, control.site_f)
    result = solver.step(state_in, state_out, control, dt=0.001)
    if result.status is sim.StepStatus.ACCEPTED:
        state_in, state_out = state_out, state_in
```

- 一个 `drive.step` 使用输入帧中全部端口的运动，联合求值一次。同一机械帧内可连续调用，所有端口共享 `sample.time` 和模型记忆。每个端口独立使用同一几何关系计算速度和载荷。合力为 `Σ Jᵢᵀ fᵢ`，关节驱动和安装点外载按速度自由度顺序分别累加。缺失出力、无效数值或投影失败时，整台驱动器不发布部分结果。
- `sample.ports[name]` 提供 `position`、`velocity`、`requested_effort`、`effort` 和可选的 `line`。例如绳索受到负拉力请求时传递零拉力。多端口没有唯一总力或总位移，顶层标量字段为 `None`。模型的其他遥测在 `sample.outputs`，编辑载荷数组不会更改模型的原始输出。
- 采用 `PointToPoint` 或 `Tendon` 时，机械求解器需要支持安装点外载。单世界示例使用 `SolverArticulation`，同构多世界可用 `SolverPhyCore(..., use_mujoco_tyx=True)`。`SolverHostWorlds` 目前只适用于没有安装点外载的驱动。
- 共享状态由一次接受或拒步统一处理。`Delay` 以驱动子步为单位延迟整组命令。命名端口用 Host 调度，外部控制器与物理模型均可读取测量。多轴保护和供能仍由模型内部处理。单轴 PD、PID、限幅和 TYX 电机仍走原单端口路径。
- 自定义 Python 模型仍实现 `ActuatorModel`。命名端口的 `initial_command` 与 `compute` 接收只读的 `position[name]`、`velocity[name]`，一次返回 `ActuatorOutput(effort={"lift": force, "swing": torque}, memory=...)`。外部适配器仍只实现一次 `evaluate(inputs, memory, dt)`，不需要了解关节编号。

### 运行 OpenModelica 示例

完整的[双端口 Python 示例](../../examples/newton_style/multiport_actuator.py)配合 [Modelica 源模型](../../examples/newton_style/SharedHydraulicDrive.mo) 和[导出脚本](../../examples/newton_style/export_shared_drive.mos)。示例用一个简化的压力方程演示共享状态，物理参数仅用于展示接口。准备可导入 PhyMeo 的 Python 环境、FMPy 和 PATH 中的 `omc` 后，从仓库根目录运行。

```shell
python -m pip install fmpy
cd examples/newton_style
omc export_shared_drive.mos
python multiport_actuator.py SharedHydraulicDrive.fmu
```

只加载可信 FMU，其中包含本机可执行代码。对应的[参考适配器](../../src/phymeo/backends/external/_fmi2.py)支持可重复实例化的 FMI 2.0 Co-Simulation 模型和 Real 信号。要绑定全部输入，单位和形状可以从文件读取。示例固定机械步首运动，每个机械步内完成两个 FMU 通信步，最后一步的端口出力交给机械系统。这里使用显式顺序耦合，没有强耦合迭代。

`state={"pressure": "initialPressure"}` 将 FMU 状态输出映射到初始化参数。首次使用参数的起始值，之后从前一个驱动子步的时间和压力重新实例化。拒步重试时回到本轮开始前已接受的时间和压力。多个状态可以逐一映射，只有无状态模型才传空字典。声明的连续状态数超过恢复映射数量时会报错。此方式每步重新加载文件，适合验证接口。**模型作者需要保证重启参数覆盖恢复运行所需的全部状态**，包括影响后续输出的离散状态。含有未暴露的阀切换历史、控制器积分或其他内部状态的模型，需要另接能可靠恢复的 `FMI(path, adapter=...)`。直接调用 `FMI(path)` 不会自动选择恢复方法。

## 4. 外部接入示例

完整示例 [external_actuator.py](../../examples/newton_style/external_actuator.py) 使用内存中的电机适配器。在可导入本仓库 `phymeo` 的环境中运行 `python examples/newton_style/external_actuator.py`，无需 TYX 或 DLL。PID 输出 9.6 V，首步返回 4.8 A、轴力矩 0.96 N·m、关节力矩 7.68 N·m，累计铜耗为 0.04608 J。

### 控制器与信号

标量 PD/PID 支持单轴与单个命名机械端口。多轴共用控制器时，使用 `ExternalController` 声明分组输入和输出。命名端口的限制与供能目前仍由模型内部处理。控制器写 `source="controller.voltage"` 的电压时，用户可单独写 `source="command"` 的使能。详见[驱动器配置](actuation.md)。

`PD` 和 `PID` 都支持 `output=Signal.VOLTAGE` 等显式声明。组件注册时省略 `output`，会从模型唯一的标准命令端口推断。也保留 `output_space="duty"` 或 `"effort"` 以兼容旧代码。显式配置底层执行后端时建议同时指明控制器输出。多个独立命令可用 `control.set_actuator(drive, **values)` 逐项更新。

若完整伺服系统已在内部闭环，声明 `"target_position": InputPort("ref", unit="rad")` 和 `"position": InputPort("measured", unit="rad")`，省略外部 PID。单关节固定传动可以直接使用 `control.set_position(drive, 0.08)`。位置目标和真实位置会分别传入黑盒。

以下文件绑定片段假定已从 `phymeo.actuation` 导入相关类型，并为 FMI 片段提供实际的 `fmi_adapter`。MRDF 归档可直接使用内置后端。变量名按实际模型填写。自定义适配器实现 [FileAdapter](../../src/phymeo/backends/external/__init__.py) 的 `validate(resource, descriptor)`、`evaluate(resource, inputs, memory, dt)`，有状态时再实现 `initial_memory(resource)`。

### 电压输入的外部直流电机

```python
motor = ExternalModel(
    name="left_motor",
    type_id="electrical.dc_motor",
    version="1",
    mechanical_port=RotationalPort(boundary="motor_shaft"),
    backend=FMI("DCMotor.fmu", adapter=fmi_adapter),
    inputs={
        "voltage": InputPort("motor.V", unit="V", source="command"),
        "velocity": InputPort("shaft.w", unit="rad/s", source="motion"),
    },
    outputs={
        "effort": OutputPort("shaft.tau", unit="N*m"),
        "motor_current": OutputPort("motor.I", unit="A"),
    },
)
drive = builder.add_actuator(
    joint=yaw, model=motor, transmission=FixedGear(ratio=8.0),
)
# 在 finalize() 和创建 control 后调用
control.set_actuator(drive, voltage=9.6)
```

这个模型直接接收电压。若上游 PID 输出占空比，需要显式完成限幅和供电电压换算，或者换用能接收占空比的模型。仅修改字段名会改变命令的物理意义。

### 液压缸与自定义黑盒

下例假定外部模型已包含阀和液压回路，`slide` 是与缸伸长同向的平移关节。实际 DLL 的变量、步进和恢复能力由应用提供的适配器验证。

```python
cylinder = ExternalModel(
    name="lift",
    type_id="hydraulic.cylinder",
    version="1",
    mechanical_port=TranslationalPort(boundary="piston_rod"),
    backend=MRDF("Lift.mrdf", precision="float32"),
    inputs={
        "position": InputPort("rod.x", unit="m", source="motion"),
        "velocity": InputPort("rod.v", unit="m/s", source="motion"),
        "valve_opening": InputPort("valve.u", unit="1", source="command"),
    },
    outputs={
        "effort": OutputPort("rod.force", unit="N"),
        "pressure_a": OutputPort("chamberA.p", unit="Pa", signal=Signal.PRESSURE),
    },
)
lift = builder.add_actuator(joint=slide, model=cylinder)
# 在 finalize() 和创建 control 后调用
control.set_actuator(lift, valve_opening=0.6)
```

用户新建人工肌肉模型时，可声明 `type_id="acme.artificial_muscle"`，输入为长度、缩短速度和激活量，输出为张力。若模型规定缩短为正，而传动规定伸长为正，应同时核对速度与力的符号。该类型沿用平移端口和通用接入流程。

### 接入范围决定组件归属

| 黑盒覆盖范围 | 黑盒的边界 | PhyMeo 负责 |
| --- | --- | --- |
| 单电机 | 电压与轴速进入，轴力矩返回 | 上游控制、供电换算、外部减速器 |
| 含阀的液压缸 | 阀开度与缸运动进入，推力返回 | 命令产生、安装几何和推力投影 |
| 完整关节伺服 | 位置目标与输出轴运动进入，输出轴力矩返回 | 下发目标、直连机械端、读取遥测 |
| 只有运动输出的黑盒 | 输入命令后强制给出位置或速度 | 需另行设计运动约束接口，首期出力路径拒绝此组合 |

## 5. 构建和兼容性检查

1. **注册。** `builder.add_actuator` 负责绑定名称、关节和传动。保留现有 `motor=`、`model=` 及可复用 `actuator=` 入口，同一物理模型只声明一次。
2. **解析。** 模型声明时冻结映射。`finalize()` 调用后端 `validate`，按适配器提供的能力检查资源和映射。没有声明文件适配器会在此处报错。
3. **核对信号。** 框架检查端口类型、量纲、控制器信号和已知 URDF 关节的旋转或平移方向。自定义传动负责几何变换。运行中检查输出缺失、非有限值和记忆长度变化。
4. **核对运行能力。** 首期只支持显式求值。外部实例必须能从给定记忆重新求值。`fixed_dt` 不匹配时在调用适配器前拒绝。
5. **建立执行计划。** 保留已有 TYX 同构批次。外部模型在 Host 上编排，每个世界和绑定单独保存记忆。冻结配置中不能存放 DLL 句柄或可变实例。

例如 `left_motor` 只接受电压。若 PID 显式声明 `output=Signal.DUTY`，构建会报错。需要添加供电换算或更换模型接口。

### 后端能力声明

**引擎提供的能力应由适配器接入，并通过调用方使用的接口公开。** 如果引擎缺少某项能力，在选择需要它的算法时报告限制。如果引擎已支持而适配器或上层封装尚未暴露，应记录为框架的接入缺口。只有接通且验证过的操作才能声明为 `True`。

[`Capabilities`](../../src/phymeo/core/capabilities.py) 是不可变的九字段声明。可从 `phymeo.backends` 或 `phymeo.actuation` 导入。字段只接受布尔值，缺省为 `False`，表示调用方不能依赖此能力。原有 `SolverCapabilities` 仍描述求解器的设备、精度和问题类型。

| 字段 | 为 `True` 时调用者能做什么 |
| --- | --- |
| `variable_dt` | 相邻两次推进可以改变步长，仍需满足后端允许的范围。 |
| `substepping` | 在一次外层提交前连续推进多个物理子步。固定步长也能分子步。 |
| `checkpoint` | 保存可用于恢复的已接受状态，包含继续求解所需的内部记忆。 |
| `restore` | 从有效检查点恢复时间和内部状态，遵守后端的归属、代次和使用次数限制。 |
| `trial_step` | 在保留已接受状态的前提下求出可检查的候选结果。 |
| `rollback` | 放弃未提交的候选结果，从同一已接受状态重算。 |
| `reset` | 恢复模型初态。 |
| `directional_derivative` | 对指定输入方向计算输出的方向导数，例如 `J @ v`。 |
| `jacobian` | 直接取得指定输入与输出之间的雅可比矩阵。 |

**查询注册对象。** 对于外部驱动，`drive.backend` 可能只是负责调度的 `Host`。从 `drive.capabilities` 读取物理模型的有效声明。多端口模型按整个实例查询。

```python
from phymeo import actuation as ac

caps = drive.capabilities
can_discard_trial = caps.trial_step and caps.rollback
can_restore_state = caps.checkpoint and caps.restore
```

同一 `ExternalBackend` 可以绑定多个模型。`external_model.backend.capabilities` 报告适配器的声明。`external_model.capabilities` 和 `drive.capabilities` 还会考虑模型的 `fixed_dt`。固定步长只关闭本模型的 `variable_dt`，其他模型和分子步能力不受影响。

**编写适配器。** `ExternalBackend` 和 `FileAdapter` 可将 `capabilities` 定义为类属性。下例展示一个通过显式记忆进行可重复试算的适配器应如何填写声明。

```python
capabilities = ac.Capabilities(
    variable_dt=True,
    substepping=True,
    trial_step=True,
    rollback=True,
    reset=True,
)
```

同一适配器服务多种文件时，覆盖 `FileAdapter.capabilities_for(self, resource)`，按具体资源返回 `Capabilities`。`FMI`、`MRDF`、`CustomDLL` 都使用这个入口，默认返回适配器的 `capabilities`。`MRDF(path)` 为 `.mrdf` 文件自动绑定内置适配器。未绑定适配器时查询得到全假，`finalize()` 仍会拒绝无法执行的文件。声明本身不会创建存档、导数或回退函数。

[`FMI.restartable`](../../src/phymeo/backends/external/_fmi2.py) 从当前 FMU 的 `canHandleVariableCommunicationStepSize` 读取可变通信步长能力。它用显式记忆重新实例化 FMU，能放弃候选试算。当前适配器未开放原生 FMU 状态句柄和导数接口，因此不承诺检查点、恢复或导数能力。旧适配器没有声明时保留原有求值路径，新增的查询保守返回全假。

### 耦合算法如何使用声明

多速率步进和耦合迭代需要分开检查。前者依次推进不同的时间段，后者多次计算同一个时间段。需要重复试算时，应逐个检查驱动和机械侧是否能放弃候选，或能否保存并恢复完整检查点。一个参与者支持回退无法保证另一方也能回退。还应检查预测器历史和控制命令是否能随本轮恢复。

耦合器接入时，应在首个物理步之前报告不满足的能力、具体参与者和接口层级，保留用户指定的耦合算法。已有 [FixedPoint](../../src/phymeo/coupling/algorithms/fixed_point.py) 可在满足条件的标量关节系统上执行试算。持久外部实例的通用保存与恢复、驱动内控制器的独立时钟和多系统联合提交仍待接入。参见[步进与回退边界](independent-stepping.md#各层的回退能力)和[能力测试](../../tests/sim_v1/test_backend_capabilities.py)。

## 6. 步进、拒步与外部状态恢复

### 可恢复文件引擎

`CheckpointAdapter` 继承 `FileAdapter`。只适用于能够在不同调用之间重建全部影响后续计算的状态的引擎。沿用 `MRDF(path, adapter=...)`、`FMI(...)` 或 `CustomDLL(...)` 的入口。应用实现 `validate(resource, descriptor)` 和 `session(resource, *, initialize)`。后者返回上下文管理器，在调用期间独占引擎，结束时关闭或归还资源。适配器可以复用持久实例。

| 时机 | 框架调用与责任 |
| --- | --- |
| `finalize()` | 以 `initialize=True` 取得配置好的初始实例。`engine.checkpoint()` 返回完整定长的有限数值序列，含时间、连续状态和离散历史 |
| 每次试算 | 以 `initialize=False` 借用实例。`engine.restore(memory)` 恢复输入，再由 `engine.step(inputs, dt)` 推进并返回文件名到标量的映射 |
| 本次调用结束 | 复制输出，保存候选检查点。无论试算是否成功都尝试恢复输入，再归还实例。恢复异常须由适配器销毁失效实例并传播错误 |
| 机械接受或拒绝 | 接受时状态帧保留候选检查点。拒绝时原帧仍可重试。重置后从初始检查点开始 |

该路径对每次调用执行完整恢复。只提供单向步进、只支持初始化或只返回指针句柄的引擎不能使用这套契约。原生字节快照、可变长度状态和提前终止仍需独立支持。需要子步能力时，适配器按实际资源声明 `substepping=True`，同时保留 `checkpoint` 和 `restore`。详见[控制器和模型同时恢复的测试](../../tests/sim_v1/test_external_model_inputs.py)。

### 步进规则

```text
反馈    已接受的关节状态 → 传动 → 执行器真实位置和速度 → 传感器 → 控制器
命令    用户目标 → 命令处理 → 可选控制器 → 供能与输入限幅 → 模型输入
求值    模型输入 + 机械反馈 + 上一驱动子步的记忆 → 候选出力、遥测与下一步记忆
出力    执行器出力 → 传动投影 → 广义力累加 → 机械求解器 → 步进回执
```

**分步调用**　`drive.step(a, out, control, dt=h)` 可调用多次。每次延续前一子步的记忆，并更新 `out.actuator(drive).time`。调用方可以修改最后一次子步生成的 `control.joint_f` 和 `control.site_f`。`solver.step(a, out, control, dt=H)` 消费载荷，接受时发布完整帧。`fixed_dt` 只约束该驱动的 `h`。详见[驱动与机械使用不同步长](independent-stepping.md)。

**外部适配规则。** 必须能从传入的状态生成可丢弃的候选结果。适配器返回 `ExternalResult(outputs, memory)`，其中 `outputs` 使用外部变量名。`out.actuator(drive).outputs` 使用公共语义名，单端口包含最终 `effort`，命名端口分别读取 `ports[name].effort`。普通适配器使用定长数值记忆，内置 MRDF 使用按帧共享的不可变输入历史。每次求值从传入帧开始。暂不支持既无法恢复也无法重放的实例。

每次驱动调用都取同一机械输入帧的运动和当时的命令。机械侧默认取该驱动最后一个子步的端口出力。若未更新驱动，机械侧沿用上次已接受的端口出力并按当前构型投影。适配器需要说明出力和遥测对应的采样时刻。

| 事件 | 机械帧和外部实例的处理 |
| --- | --- |
| 准备后、求解前取消 | `control.clear_actuation()` 撤销全部候选值。重新下发修改后的命令再计算。 |
| `ACCEPTED` | 外部候选状态和机械帧一起生效。外部提交若可能失败，需要在发布前处理，确认阶段不得再次推进。 |
| `REJECTED` | 保留输入帧，丢弃候选或恢复快照。恢复失败时进入未知状态，禁止继续重试。 |
| `UNKNOWN` | 停止步进，同步重置机械系统和外部实例，重新取得有效缓冲区。 |
| `PARTIAL` | `SolverHostWorlds.step_worlds` 只发布成功世界的候选记忆，其他世界保留原历史。 |
| 重置或关闭 | 状态重置时恢复模型初始记忆。内置 MRDF 支持 `with` 或 `close()`，自定义适配器自行管理资源。 |

推进外部实例前要校验输入帧、命令和步长。若一个驱动子步失败，其上一成功子步仍可读取。要放弃本轮全部试算，调用 `control.clear_actuation()`。现有 `ActuatorModel.compute` 约定无副作用，因此有状态黑盒的生命周期由运行时适配器管理。

## 7. 开发顺序与验收

| 改动 | 建议落点 | 最小验收 |
| --- | --- | --- |
| 增加内置物理模型 | `models/`、`command.py`、`state.py`。需要 TYX 时扩展后端批次和校验 | 静态参考值、反转、边界、初始状态、拒步重试。CPU 与 CUDA 同输入对照。 |
| 定义模型描述与端口 | `models/descriptor.py`、`models/registry.py`、`ActuationPlan.compile` | 两个同类型模型接受不同命令。正确连接能运行，缺少端口、量纲错误和重复绑定均在步进前报错。 |
| 接入首个外部模型 | 先做内存中的参考适配器，再接实际文件。接入公共发布和恢复路径 | 同一电机在第 1 节初始条件下分别接收 0.4 占空比或 9.6 V，理想等效模型的轴力矩和关节力矩一致。 |
| 增加有状态外部后端 | `backends/external/`、`Actuator.step`、`FramePublisher` | 人为拒绝一次再重试，与一次成功的轨迹一致。模拟恢复失败、重复步进、重置和关闭。 |
| 扩展其他物理域 | 复用描述、映射和运行实例。新传动单独实现几何映射 | 旋转与平移端口不能误接。负传动比、多关节和多世界测试分别验证功率、出力累加和记忆隔离。 |

### 提交改动前

- [ ] 标出物理边界、输入输出、单位、正方向及模型已包含的控制和传动环节。
- [ ] 记录当前能力、拟议能力及验证过的设备和后端。示例使用的外部变量名与实际清单对应。
- [ ] 覆盖正常步进、失败与重试、重置、重复实例隔离。关闭或构建失败后无残留实例。
- [ ] 同步更新[执行器使用说明](actuation.md)、接口版本和必要的迁移说明。保持已有模型的默认行为可复现。

相关测试可从 [组件组合与自定义模型](../../tests/sim_v1/test_actuation.py)、[显式步进和事务](../../tests/sim_v1/test_actuation_step.py)、[Newton/TYX 物理对照](../../tests/sim_v1/test_newton_actuation.py) 开始。带 TYX 和 CUDA 的环境可在仓库根目录运行下列回归测试。

```shell
python -m pytest -q tests/sim_v1/test_backend_capabilities.py tests/sim_v1/test_actuation.py tests/sim_v1/test_actuator_ports.py tests/sim_v1/test_multiport_actuation.py tests/sim_v1/test_actuation_step.py tests/sim_v1/test_newton_actuation.py --require-tyx
```

[端口与适配器测试](../../tests/sim_v1/test_actuator_ports.py) 覆盖内存模型、示例文件适配器、状态重试、延迟、复合伺服、单位转换和 TYX 混合求值。[多端口测试](../../tests/sim_v1/test_multiport_actuation.py) 覆盖共同出力、反馈、拒步与状态恢复。在安装 FMPy 且 `omc` 可用的环境中，该文件还会编译并运行真实的 FMU。
