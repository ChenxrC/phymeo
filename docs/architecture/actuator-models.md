# PhyMeo 执行器模型架构与接入指南

**设计决策**　内置模型和外部模型分开实现，共用物理类型、端口定义、挂接入口和步进规则。用户可以提供一个全新的驱动类型。框架根据端口和运行能力判断它能否接入。

**实现状态**　2026-12-15。已接通内置模型和可重放的外部适配器。`FMI`、`MRDF`、`CustomDLL` 提供文件绑定入口，仍需具体的 `FileAdapter`。目前没有附带 FMU 加载器、MRDF 运行库或通用 DLL 调用实现。步进约定见[公共同步求解](public-solver-path.md)，内置模型见[执行器与传动](actuation.md)。

| 要做的改动 | 先看哪里 |
| --- | --- |
| 给内置电机增加物理方程、状态或限幅 | [代码入口](#1-当前实现与修改入口) · [验收](#7-开发顺序与验收) |
| 接入 FMU、DLL 或用户定义的黑盒 | [端口定义](#3-类型模型描述与端口) · [电机示例](#电压输入的外部直流电机) · [兼容性检查](#5-构建和兼容性检查) |
| 更换电机、液压缸或整套伺服系统 | [模块边界](#2-目标架构与模块边界) · [组件归属](#接入范围决定组件归属) |
| 处理拒步、重置、多个实例或并行世界 | [状态恢复](#6-步进拒步与外部状态恢复) · [验收](#7-开发顺序与验收) |

## 1. 当前实现与修改入口

| 现有代码 | 职责和边界 |
| --- | --- |
| [ModelBuilder.add_actuator](../../src/phymeo/sim/_builder.py) · [Actuator 与 ActuatorHandle](../../src/phymeo/actuation/actuator.py) | 组合控制器、模型、传感器、传动、限制、供能和后端。一个配置可以多次绑定，每次返回独立句柄。 |
| [ActuatorModel](../../src/phymeo/actuation/models/base.py) · [IdealMotor](../../src/phymeo/actuation/models/ideal_motor.py) · [DCMotor](../../src/phymeo/actuation/models/dc_motor.py) | 模型配置冻结。`initial_command` 定义输入，`initial_memory` 声明初始记忆。标量模型用 `compute` 返回候选输出，直流电机由 TYX 批量计算。 |
| [命令](../../src/phymeo/actuation/command.py) · [Control 与 State](../../src/phymeo/sim/_buffers.py) | 已有 `PDCommand`、`DutyCommand`、`EffortCommand`。`set_position` 支持单关节固定传动，`set_actuator` 接收执行器侧输入。 |
| [Transmission](../../src/phymeo/actuation/transmissions/base.py) · [坐标解析](../../src/phymeo/actuation/transmissions/coordinates.py) | 每个执行器有一个标量机械端口，可以通过传动连接同一世界的多个关节。同一驱动通道的内置 PD 增益需为零。 |
| [Backend](../../src/phymeo/actuation/backends/base.py) · [NativeTYX](../../src/phymeo/actuation/backends/native_tyx.py) | `Host` 执行标量模型，`NativeTYX` 校验可用组合并批量求值。现有 TYX 路径仅支持固定理想供能。 |
| [ActuationPlan 与 ActuationSystem](../../src/phymeo/actuation/system.py) · [FramePublisher](../../src/phymeo/sim/_publication.py) | 前者编译绑定和批次、计算候选值，后者将已接受的机械状态与执行器记忆一起发布。 |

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
    receipt = solver.step(a, out, control, dt=0.001)
    if receipt.status is not sim.StepStatus.ACCEPTED:
        raise RuntimeError(receipt.reason)
    sample = out.actuator(drive)
    print(sample.electrical.motor_current, sample.effort, out.drive_effort[0])
```

预期约为 **4.8 A、0.96 N·m、7.68 N·m**。此例使用自动步进，单臂的 `yaw` 对应第一个速度自由度。占空比 0.4 产生 9.6 V 端电压，电阻 2 Ω。理想 8 倍减速把轴力矩放大 8 倍。

## 2. 目标架构与模块边界

下图展示目标架构。内置模型已有 `IdealMotor` 和 `DCMotor`，控制器已有 PD 和 PID，命令接口已有 `Delay`。其余装置、FOC、串级控制、神经网络、共享电源和隐式驱动力仍在规划中。`BuiltinModel` 是内置实现的分类，实际模型直接继承 `ActuatorModel`。

```text
PhyMeo
├── Simulation
│   ├── ModelBuilder / Model / State / Control
│   └── JointTargetMode                     按已有通道和增益读取关节驱动模式
├── Actuation
│   ├── Actuator / ActuatorHandle           组合配置与绑定
│   ├── ActuationPlan / ActuationSystem     编译、求值、步进协调
│   ├── CommandInterface                    延迟、采样保持、滤波
│   ├── Controller                          PD、PID、FOC、串级控制、神经网络
│   ├── ActuatorModel                       统一物理接口
│   │   ├── BuiltinModel
│   │   │   ├── Ideal                       IdealMotor、IdealForce
│   │   │   ├── Electrical                  DCMotor、PMSM、BLDCMotor、InductionMotor
│   │   │   ├── Hydraulic                   HydraulicCylinder、HydraulicMotor
│   │   │   ├── Pneumatic                   PneumaticCylinder、PneumaticMotor
│   │   │   └── Composite                   ServoSystem、ElectroHydraulicActuator
│   │   └── ExternalModel                   用户类型 + 描述信息 + 变量映射
│   ├── Transmission                        运动映射与出力投影
│   ├── Sensor / Limits / PowerSupply       测量、信号限幅与供能
│   └── EffortMode                          显式或隐式求值策略
├── 公共模型接入能力
│   ├── ModelDescriptor / ModelRegistry     类型、版本、端口与能力
│   ├── InputPort / OutputPort / PortMapping
│   └── Backend                             Host、NativeTYX、FMI、MRDF、CustomDLL
└── Solvers                                 机械动力学、约束、接触和刚柔耦合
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

关节内置驱动走 `set_drive` 和 `set_joint_targets`。外接执行器走 `add_actuator` 和执行器句柄。电压、压力、占空比等信号由装置声明，关节模式可以保持稳定。一个电机带多个关节时，命令发往执行器，传动负责分配广义力。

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
    ├── base.py、native_tyx.py       保留现有计算接口
    └── external/                  ExternalBackend、FileAdapter 与文件绑定
```

当电源、传动或其他物理域复用这些接口时，再把通用描述和适配器下沉到公共模块，保留原导入路径。现有 [coupling/ports.py](../../src/phymeo/coupling/ports.py) 描述世界点运动和冲量响应，模型变量映射应独立定义。

## 3. 类型、模型描述与端口

同一个 `electrical.dc_motor` 可以接受占空比、电压或速度目标。接入时先检查实际输入和输出，再决定能否沿用原控制器。增加用户类型时，无需修改全局枚举或给每个后端派生一个电机类。

### ModelDescriptor 的最小字段

| 字段 | 含义与约束 |
| --- | --- |
| `type_id`、`version` | 物理类型和接口版本。实例名称在 `ExternalModel` 或注册时指定，绑定名在所属世界内唯一。 |
| `mechanical_port` | 旋转或平移、机械边界所在轴或作用点、正方向。首期限定一个标量端口。 |
| `inputs`、`outputs` | 输入和输出分别映射到 `InputPort`、`OutputPort`。目前只支持标量。每个模型须声明一个机械出力，所有声明的输出都必须返回。 |
| `ExternalModel.fixed_dt` | 可选固定步长，在每次求值前检查。外部状态通过 `initial_memory()` 与 `ExternalResult.memory` 往返。 |
| `ExternalModel.backend` | 实现 `ExternalBackend` 或使用带显式适配器的文件绑定。若资源内容可能变化，应将版本或摘要作为适配器的冻结字段纳入模型指纹。 |

每个 `ModelRegistry()` 单独保存模板。调用 `registry.register(descriptor)` 按 `(type_id, version)` 登记，同键异义会报错。用 `registry.create(type_id, version="1", backend=adapter)` 创建模型。也可以直接声明 `ExternalModel`。最终绑定的描述用 `model.actuation.descriptor(drive)` 查询。

### 机械端口与信号方向

方向以执行器模型为参照。首期采用机械系统提供运动、执行器返回出力的双向耦合。

| 机械端口 | 来自机械系统 | 返回机械系统 | 正功率约定 |
| --- | --- | --- | --- |
| `RotationalPort` | 角度 rad、角速度 rad/s | 力矩 N·m | 轴力矩乘角速度为正时，执行器向机械系统做功 |
| `TranslationalPort` | 位移 m、速度 m/s | 力 N | 推力乘速度为正时，执行器向机械系统做功 |

模型可以只消费所需的运动量，例如只读取轴速。命令、运动反馈和遥测分开声明。`target_position` 指期望位置，`position` 指真实位置。`motor_current` 是绕组电流，`supply_current` 是供电电流，两者不能互换。

`PortMapping` 冻结语义名与外部变量的对应关系。`InputPort` 的 `position`、`velocity` 默认读取真实运动，其余输入默认读取命令。`source` 可显式指定 `"motion"` 或 `"command"`。角度、转速、长度、压力等支持[单位表](../../src/phymeo/actuation/models/descriptor.py)中的线性换算，`sign=-1` 反向。内部值采用 SI，用户自定义量需提供单位。非标量、偏置、非线性变换由适配器处理。

理想传动使用同一行雅可比计算速度和广义力。设执行器位移为 `x(q)`，则 `J = ∂x/∂q`、`v = J q̇`、`τ = Jᵀ f`。可用 `τᵀ q̇ = f v` 检查方向和比例。液压缸连接转动关节时，由几何传动根据缸长变化投影推力，不能直接把 N 写进 N·m 通道。

## 4. 外部接入示例

完整示例 [external_actuator.py](../../examples/newton_style/external_actuator.py) 使用内存中的电机适配器。在可导入本仓库 `phymeo` 的环境中运行 `python examples/newton_style/external_actuator.py`，无需 TYX 或 DLL。PID 输出 9.6 V，首步返回 4.8 A、轴力矩 0.96 N·m、关节力矩 7.68 N·m，累计铜耗为 0.04608 J。

### 控制器与信号

`PD` 和 `PID` 都支持 `output=Signal.VOLTAGE` 等显式声明。组件注册时省略 `output`，会从模型唯一的标准命令端口推断。也保留 `output_space="duty"` 或 `"effort"` 以兼容旧代码。显式配置底层执行后端时建议同时指明控制器输出。多个独立命令可用 `control.set_actuator(drive, **values)` 逐项更新。

若完整伺服系统已在内部闭环，声明 `"target_position": InputPort("ref", unit="rad")` 和 `"position": InputPort("measured", unit="rad")`，省略外部 PID。单关节固定传动可以直接使用 `control.set_position(drive, 0.08)`。位置目标和真实位置会分别传入黑盒。

以下文件绑定片段假定已从 `phymeo.actuation` 导入相关类型，并提供实际的 `fmi_adapter` 和 `mrdf_adapter`。变量名按实际模型填写。适配器实现 [FileAdapter](../../src/phymeo/actuation/backends/external/__init__.py) 的 `validate(resource, descriptor)`、`evaluate(resource, inputs, memory, dt)`，有状态时再实现 `initial_memory(resource)`。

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
    backend=MRDF("Lift.dll", adapter=mrdf_adapter),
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

## 6. 步进、拒步与外部状态恢复

```text
反馈    已接受的关节状态 → 传动 → 执行器真实位置和速度 → 传感器 → 控制器
命令    用户目标 → 命令处理 → 可选控制器 → 供能与输入限幅 → 模型输入
求值    模型输入 + 真实运动 + 已接受的记忆 → 候选出力、遥测与下一步记忆
出力    执行器出力 → 传动投影 → 广义力累加 → 机械求解器 → 步进回执
```

**现有步进语义。** `actuation.step(a, control, dt=dt)` 准备候选值，`solver.step(a, out, control, dt=dt)` 复用结果并在接受时发布完整帧。`actuation.commit()` 确认这一帧并释放准备记录。自动模式下由求解器完成求值与发布。两条路径均只推进一次。判断整步成功使用 `receipt.status is sim.StepStatus.ACCEPTED`。

**外部适配规则。** 必须能从已接受状态生成可丢弃的候选结果。适配器返回 `ExternalResult(outputs, memory)`，其中 `outputs` 使用外部变量名。`out.actuator(drive).outputs` 使用公共语义名并包含最终 `effort`。框架管理定长数值记忆，适配器自行确保每次求值从传入的记忆开始。暂不支持只能向前推进且无法恢复的实例。

首期显式接口使用步首运动和命令计算本步出力，在区间 `[t, t + dt)` 内保持。适配器要声明出力和遥测的采样时刻。若黑盒只能提供步末力矩，需要先明确采用哪种离散耦合方案，避免把步末数据当作步首数据。

| 事件 | 机械帧和外部实例的处理 |
| --- | --- |
| 准备后、求解前取消 | `discard()` 撤销全部候选值。重新下发修改后的命令再计算。 |
| `ACCEPTED` | 外部候选状态和机械帧一起生效。外部提交若可能失败，需要在发布前处理，确认阶段不得再次推进。 |
| `REJECTED` | 保留输入帧，丢弃候选或恢复快照。恢复失败时进入未知状态，禁止继续重试。 |
| `UNKNOWN` | 停止步进，同步重置机械系统和外部实例，重新取得有效缓冲区。 |
| `PARTIAL` | `SolverHostWorlds.step_worlds` 的自动路径按世界选择候选记忆。部分提交不使用显式准备接口。 |
| 重置或关闭 | 状态重置时恢复模型初始记忆。外部资源的申请与释放由应用适配器负责。 |

推进外部实例前要校验输入帧、命令和步长。若多个外部组件中途有一个失败，应撤销本步已经试算的所有相关实例。现有 `ActuatorModel.compute` 约定无副作用，因此有状态黑盒的生命周期由运行时适配器管理。

## 7. 开发顺序与验收

| 改动 | 建议落点 | 最小验收 |
| --- | --- | --- |
| 增加内置物理模型 | `models/`、`command.py`、`state.py`。需要 TYX 时扩展后端批次和校验 | 静态参考值、反转、边界、初始状态、拒步重试。CPU 与 CUDA 同输入对照。 |
| 定义模型描述与端口 | `models/descriptor.py`、`models/registry.py`、`ActuationPlan.compile` | 两个同类型模型接受不同命令。正确连接能运行，缺少端口、量纲错误和重复绑定均在步进前报错。 |
| 接入首个外部模型 | 先做内存中的参考适配器，再接实际文件。接入公共发布和恢复路径 | 同一电机在第 1 节初始条件下分别接收 0.4 占空比或 9.6 V，理想等效模型的轴力矩和关节力矩一致。 |
| 增加有状态外部后端 | `backends/external/`、`ActuationSystem`、`FramePublisher` | 人为拒绝一次再重试，与一次成功的轨迹一致。模拟恢复失败、重复确认、重置和关闭。 |
| 扩展其他物理域 | 复用描述、映射和运行实例。新传动单独实现几何映射 | 旋转与平移端口不能误接。负传动比、多关节和多世界测试分别验证功率、出力累加和记忆隔离。 |

### 提交改动前

- [ ] 标出物理边界、输入输出、单位、正方向及模型已包含的控制和传动环节。
- [ ] 记录当前能力、拟议能力及验证过的设备和后端。示例使用的外部变量名与实际清单对应。
- [ ] 覆盖正常步进、失败与重试、重置、重复实例隔离。关闭或构建失败后无残留实例。
- [ ] 同步更新[执行器使用说明](actuation.md)、接口版本和必要的迁移说明。保持已有模型的默认行为可复现。

相关测试可从 [组件组合与自定义模型](../../tests/sim_v1/test_actuation.py)、[显式步进和事务](../../tests/sim_v1/test_actuation_step.py)、[Newton/TYX 物理对照](../../tests/sim_v1/test_newton_actuation.py) 开始。带 TYX 和 CUDA 的环境可在仓库根目录运行下列回归测试。

```shell
python -m pytest -q tests/sim_v1/test_actuation.py tests/sim_v1/test_actuator_ports.py tests/sim_v1/test_actuation_step.py tests/sim_v1/test_newton_actuation.py --require-tyx
```

[端口与适配器测试](../../tests/sim_v1/test_actuator_ports.py) 覆盖内存模型、示例文件适配器、状态重试、延迟、复合伺服、单位转换和 TYX 混合求值。真实 FMU、MRDF 和自定义 DLL 需要分别完成文件级集成验证。
