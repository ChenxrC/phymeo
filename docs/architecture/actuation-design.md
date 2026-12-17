# PhyMeo 公用驱动架构设计

**架构设计 · 2026-12-17**　驱动统一通过 `builder.add_actuator()` 注册。控制器作为 `controller=` 传入，物理模型作为 `model=` 传入。每个输入在自身端口上声明来源。用户沿用 `Control` 写入命令，通过 `state.actuator(drive)` 读取整台驱动的状态。

**实现范围**　已支持独立控制周期、分组信号、模型直读测量、机械端口按步内时刻采样和可恢复的文件引擎。见[双轴控制示例](../../examples/newton_style/external_controller.py)、[双缸区间示例](../../examples/newton_style/interval_hydraulics.py)和[外部模型输入测试](../../tests/sim_v1/test_external_model_inputs.py)。[内置 MRDF 后端](mrdf.md)通过 MWS 执行可信文件，拒步时靠重放恢复。不可逆推进、命名端口的独立供能与保护仍属后续设计。

## 1. 用户如何选择组合

| 设备 | `controller=` | `model=` | 机械连接 |
| --- | --- | --- | --- |
| 开环直流电机 | 省略，用户下发占空比 | `DCMotor` | 单关节 |
| 位置伺服 | `PID` | `DCMotor` 或电压电机 | 关节与齿轮 |
| 双轮车的两份 MRDF | `ExternalController`，周期 1 ms | `ExternalModel`，周期 125 µs | 四个旋转端口 |
| 自带轨迹与闭环的 RobotR3 | 省略，控制包含在文件中 | 一个六轴 `ExternalModel` | 六个旋转端口，另读法兰观测 |
| 共享油源的双缸系统 | 省略时用户下发两路阀指令 | 一个双缸 `ExternalModel` | 两套两点传动 |

**一次注册返回一个 `Actuator`。** 一份同时推进四根轴、共享母线的模型，每个到期步求值一次。控制器的更新次数、模型的输入数和机械端口数分别由各自的声明确定。

### 普通电机继续使用简写

以下片段使用当前 API，假设已经安装 TYX 并取得 `joint1`。

```python
from phymeo import actuation as ac

motor = builder.add_actuator(
    joint=joint1,
    model=ac.DCMotor(kt=0.2, resistance=2.0, supply_voltage=24.0),
    controller=ac.PID(kp=2.0, ki=0.1, kd=0.02, timestep=0.001),
    transmission=ac.FixedGear(ratio=10),
    timestep=0.0002,
)

# 其余关节、设备和连接也在 finalize 之前完成
model = builder.finalize()
control = model.control()
control.set_position(motor, 0.2)
```

内联的 PID 属于这台电机。框架连接编码器和唯一匹配的占空比输入。`set_position` 的 0.2 rad 在关节侧，经 10 倍传动比换算为电机侧 2 rad。无控制器时可以直接 `control.set_actuator(motor, duty=0.4)`。

### PID 写电压，用户写使能

下例展示多来源输入。模型作者可以将以下声明保存在设备库中。引号内的 `V1`、`enableIn`、`w` 和 `T` 是示例文件的变量名。

```python
voltage_motor = ac.ExternalModel(
    type_id="example.voltage_motor",
    backend=ac.MRDF("Motor.mrdf", precision="float32"),
    mechanical_port=ac.RotationalPort(),
    inputs={
        "voltage": ac.InputPort("V1", unit="V", source="controller.voltage"),
        "enable": ac.InputPort("enableIn", unit="1", source="command"),
        "velocity": ac.InputPort("w", unit="rad/s", source="motion.velocity"),
    },
    outputs={"torque": ac.OutputPort("T", unit="N*m")},
)
```

应用作者只需组合和下发目标。以下片段与上面的普通电机示例分别建模。

```python
motor = builder.add_actuator(
    joint=joint1,
    model=voltage_motor,
    controller=ac.PID(kp=10, ki=2, output=ac.Signal.VOLTAGE),
)
model = builder.finalize()
control = model.control()
control.set_position(motor, 0.2)
control.set_actuator(motor, enable=1.0)
```

控制器接收目标位置和编码器测量，输出 `voltage`。用户可以同时修改位置目标与 `enable`。直接写电压时应提示该输入已由 PID 提供。用于开环时可将同一电压端口的来源改为 `command`，物理类型和后端变量名保持不变。

## 2. 模块与职责

```text
PhyMeo
├── Simulation
│   ├── ModelBuilder        add_actuator、finalize
│   ├── Model               逻辑实例与已解析的端口
│   ├── Control             用户目标和命令
│   ├── State               机械状态及各驱动的已接受状态
│   └── JointTargetMode     机械求解器原生的关节目标通道
├── Actuation
│   ├── Actuator            注册、绑定、step、State
│   ├── Controllers         Controller、PD、PID、ExternalController
│   ├── Models              ActuatorModel、IdealMotor、DCMotor、ExternalModel
│   ├── Signals             Signal、EffortMode
│   ├── Ports               InputPort、OutputPort、PortMapping
│   │                       RotationalPort、TranslationalPort
│   ├── Sensors             编码器、测量处理、场景观测
│   ├── CommandInterface    命令延迟、采样保持、滤波
│   ├── Limits / Power      限制与供能
│   ├── Transmissions       Direct、FixedGear、PointToPoint、Tendon 等
│   └── Backends            Host、NativeTYX 和共享文件后端的兼容入口
├── Backends
│   └── External            FMI、MRDF、CustomDLL、文件变量、数值记忆和执行资源
├── Coupling
│   ├── Algorithms          交换顺序、试算、收敛和载荷选择
│   ├── Predictors          可选的运动或出力预测
│   └── Interpolation       在通信区间内取样
└── Solvers
    ├── SolverCoupled       驱动与机械联合步进，或按名称协调多个独立求解器
    ├── SolverExternal      具有独立时钟、输入、输出和状态的外部系统
    └── 机械求解器            动力学、约束、接触和刚柔体求解
```

这是职责图，现有 Python 导入路径保持稳定。文件接入在 `phymeo.backends` 中实现。完整物理系统使用 [SolverExternal 与独立求解器交换](solver-exchange.md)。

驱动候选状态和载荷由[步进工作区](../../src/phymeo/sim/_actuation.py)组织。`Control` 保留命令和待施加载荷的访问入口。试算可以借用这些载荷，正式推进才消费本次请求。

- `Controller` 是控制算法基类。`ExternalController` 在同一位置运行外部控制文件，接收目标和测量量，返回命名信号。纯控制算法允许没有机械端口。
- `ActuatorModel` 描述设备的物理行为。每个机械端口返回一个力或力矩，还能返回电流、压力等遥测。`Actuator` 负责组织组件并提供统一的驱动步进。
- `ExternalController` 和 `ExternalModel` 共用变量绑定、实例管理和后端能力检查。一个驱动可组合多个执行后端，例如 Host 上的 PID 与 MRDF 电机，或两份各自持有会话的 MRDF。
- `Transmission` 从机械系统读取运动并投影载荷。`Site` 由场景定义。IMU、接触和几何等测量复用 `phymeo.sensors`，驱动只声明要读哪些观测。
- 同一份控制器配置用于多次注册时，每台驱动有独立的积分、历史和时钟。一个控制器可以同时控制同一物理模型的多个轴。若多个独立驱动必须共享同一控制器状态，本版由应用在外层计算一次，分别通过 `control.set_actuator` 传入命令。禁止通过复用 Python 对象隐式共享运行状态。

## 3. 每个输入只声明一次来源

`InputPort.source` 使用当前驱动内部的逻辑名称。`finalize()` 解析名称并冻结为 `PortMapping`，步进时按已解析的索引读取。映射只记录来源和转换规则，数值仍保存在命令、状态或本轮试算的缓冲区中。

| 来源 | 含义 | 示例 |
| --- | --- | --- |
| `command` | 同名用户命令，持续保持到下一次写入 | `enable`、`lift_valve`、位置目标 |
| `motion` | 保留现有简写，由输入名称确定端口和运动量 | `velocity`、`left_wheel.position` |
| `motion.velocity`、`motion.<轴名>.position` | 单轴或指定机械端口的真实运动或本次耦合试算运动 | 电机转速、缸行程 |
| `sensor.<名称>` | 外部控制器和外部物理模型都可读取 `sensor=` 提供的命名测量 | `sensor.normal`、`sensor.flange_angle` |
| `time` | 读取当前组件本次调用的起始时间，单位为秒 | 控制采样时刻、液压积分步起点 |
| `controller.<名称>` | 当前驱动控制器的输出 | `controller.voltage`、`controller.duty` |
| `model.<名称>` | 当前物理模型已经产生的反馈 | `model.bus_voltage`、`model.motor_current` |

`source` 只引用本驱动范围内的端口。外部文件的变量名允许含点号和数组下标，按原名交给适配器。用户不需要为同一个输入再写一条连接语句。

### 默认规则和错误处理

1. 显式来源优先。省略来源时保留位置、速度的运动绑定，以及简单电机的开环命令。对内置 PD/PID，只有唯一兼容的模型输入可以自动匹配。保留未指定来源这一信息直到完成组合，避免把用户明确声明的 `command` 改给控制器。
2. 每个输入只有一个写入方。同一输出可供多个输入使用。构建时检查命令冲突、候选来源、机械端口和静态信号类型。传感器的实际返回值在采样时检查，文件输出在对应调用返回后检查。缺失的测量不会变成用户命令。
3. 校验物理量、类型、单位、通道顺序、参考侧和初值。角速度的 rpm 可以换算成 rad/s。占空比变成伏特需要电源或驱动电路模型。混合物理量按具名字段描述，同量纲向量可声明固定形状。
4. 单轴是只有一个默认端口的特例。改为命名轴后，控制、测量、保护和供能继续可用。每个机械端口只绑定一条传动，多条传动允许作用于同一关节。理想传动用同一构型的 `v = J q̇` 与 `τ = Jᵀ f` 保持功率一致。两点传动在安装点施加等大反向力。

### 模型、文件和场景的分工

| 语义 | 例子 | 谁负责 |
| --- | --- | --- |
| 用户可写的命令 | 关节位置目标、使能、阀开度 | `finalize()` 从实际绑定推导，`Control` 按此校验 |
| 组件接口 | PID 输出电压，电机接收电压、转速 | 组件作者指定信号和方向。框架推断单位和形状，作者可显式指定或修正 |
| 外部文件映射 | `voltage → V1`、`bus_voltage → busVoltage` | 适配器绑定文件变量名、引用号、量纲换算、符号及分组顺序 |
| 机械端口 | 轮轴、转子、活塞杆 | 物理模型声明机械边界，传动声明安装位置、正方向和零点 |

`ModelDescriptor` 描述物理模型的公共接口。控制器复用同一套输入输出声明。文件别名和装配时的信号来源可与端口内联书写，内部将二者与物理类型分开保存。`ModelRegistry` 只按公共语义检查类型与版本冲突。实例绑定、外部资源摘要和实际来源进入仿真指纹，仍能重现具体装配。

`ActuationPlan` 保持内部使用。扩展已有 `compile`，生成命令表、测量与端口索引、计算顺序和批次。用户能写的字段从控制器的用户目标和模型中仍由用户持有的输入合并得到。`Control.set_actuator`、界面和训练动作共用这份结果。物理模型的 `descriptor.commands` 仍描述该模型的物理输入。设备的分批方式不得改变逻辑实例身份。

保护逻辑明确标注作用位置。驱动电压或电流保护、传动前力矩限制和机械关节限幅分别保留。模型已经含有共享母线或液压源时，直接使用其供能状态和测量输出，避免重复计算同一电源。

## 4. 双轮车的两份 MRDF 如何组合

### 应用作者只注册一次

`route_controller` 和 `electrical_drive` 是设备库提供的可复用定义。通过 `sensor=wheel_measurements` 接入本车的测量。`wheel_measurements.signals(state)` 返回键为 `axes`、`normal` 和 `geometry` 的映射。

```python
drive = builder.add_actuator(
    name="drive",
    controller=route_controller,
    model=electrical_drive,
    sensor=wheel_measurements,
    transmissions={
        "left_wheel": ac.Direct(left_wheel),
        "right_wheel": ac.Direct(right_wheel),
        "left_hip": ac.Direct(left_motor_shaft),
        "right_hip": ac.Direct(right_motor_shaft),
    },
)

model = builder.finalize()
```

```text
Actuator "drive"
├── sensor       轴观测、轮地法向反馈、姿态和几何信息
├── controller   WheelRouteControl.mrdf               1 ms
│   ├── 输入     sensor.axes、sensor.normal、sensor.geometry、model.bus_voltage
│   └── 输出     duty[10] 及诊断量
├── model        RotorElectrical_test.mrdf            125 µs
│   ├── 输入     controller.duty、四轴角度和四轴角速度
│   └── 输出     四轴力矩、母线电压和八路电流
└── transmissions  左轮、右轮、左髋高速转子、右髋高速转子
```

### 模型作者声明端口和时间步长

下面展示设备定义中的关键字段。`drive_outputs` 包含四个端口的力矩、`bus_voltage` 和八个电流。观测组的每个通道按设备协议预先整理。`initial_bus_voltage` 由设备初始条件给出。示例略去不参与反馈的控制诊断信号。另见[四转子运行示例](../../examples/newton_style/mrdf_actuator.py)和[两个真实 MRDF 共同运行与拒步重试](../../tests/sim_v1/test_mrdf_native.py)。

```python
route_controller = ac.ExternalController(
    backend=ac.MRDF("WheelRouteControl.mrdf", precision="float32"),
    timestep=0.001,
    inputs={
        "axes": ac.InputPort("axes", source="sensor.axes"),
        "normal": ac.InputPort("normal", source="sensor.normal"),
        "geometry": ac.InputPort("geometry", source="sensor.geometry"),
        "bus_voltage": ac.InputPort(
            "busVoltage", source="model.bus_voltage", default=initial_bus_voltage,
        ),
    },
    outputs={
        "duty": ac.OutputPort("duty"),
    },
)

axes = ("left_wheel", "right_wheel", "left_hip", "right_hip")
motor_inputs = {
    "duty": ac.InputPort("duty", source="controller.duty"),
}
for i, axis in enumerate(axes, start=1):
    motor_inputs[f"{axis}.position"] = ac.InputPort(f"axes[{i}]")
    # 这个版本的电驱文件把四路角速度误标为 rad。
    motor_inputs[f"{axis}.velocity"] = ac.InputPort(f"axes[{i+4}]", unit="rad/s")

electrical_drive = ac.ExternalModel(
    type_id="example.four_axis_drive",
    backend=ac.MRDF("DualWheelRobot_Electrical_RotorElectrical_test.mrdf", precision="float32"),
    fixed_dt=0.000125,
    mechanical_ports={axis: ac.RotationalPort() for axis in axes},
    inputs=motor_inputs,
    outputs=drive_outputs,
)
```

框架从两个文件各自的 `modelDescription.xml` 找到 `duty[1]` 至 `duty[10]`，按数字顺序组成十路占空比。若设备协议要求严格固定为十路，可以显式写 `shape=(10,)`，文件变更时会检查长度。`source="controller.duty"` 指定电驱的占空比来自控制器。参见[信号单位与形状](actuator-models.md#信号单位与形状)。

| 数据 | 取值规则 |
| --- | --- |
| 控制器的 23 个标量输入 | 8 个机械观测、2 个法向反馈、12 个几何量、1 个已接受的母线电压 |
| 控制器的 58 个标量输出 | 10 路占空比作为一组接到驱动，其他 48 个量可以只记录 |
| 电驱的 18 个标量输入 | 10 路占空比由上游写入，4 个角度、4 个角速度从四个机械端口取得 |
| 电驱的 13 个标量输出 | 4 个力矩、母线电压、左右轮各 3 路相电流和 1 路 q 轴电流 |

**两个文件都叫 `axes` 的变量需要分别绑定。** 旧工程把机械观测的第 0–7 列送到控制器，第 16–23 列送到电驱，列号从零开始。髋部电驱读取减速器前的高速转子。控制器使用实际观测，电驱的区间内运动可由算法插值。电驱 XML 将八项均标为 rad，交换协议后四项为 rad/s。映射需显式记录单位校正，并给出诊断。相同名称和数组长度不足以推断连接。

## 5. 另外两种设备如何接入

### 自带轨迹与控制器的六轴驱动

RobotR3 每轴有五个输入。法兰角、角速度和角加速度来自机械侧的只读观测，转子角度与角速度来自受力端口。每轴返回 `motorTau`，`controlAngle` 和 `controlW` 是只读参考输出。起始角、终止角及增益属于模型参数。当前导出文件没有逐步下发位置目标的输入。

```python
arm = builder.add_actuator(
    model=r3_drive,
    sensor=flange_measurements,
    timestep=0.001,
    transmissions={
        "axis1": ac.Direct(rotor1),
        "axis2": ac.Direct(rotor2),
        "axis3": ac.Direct(rotor3),
        "axis4": ac.FixedGear(joint4, ratio=-99),
        "axis5": ac.FixedGear(joint5, ratio=79.2),
        "axis6": ac.FixedGear(joint6, ratio=-99),
    },
)
```

旧 RobotR3 有两种接线。分拆的 ME FMU 读取转子运动。带控制器的 MRDF 每轴还读取三项法兰观测，直接将 `sensor=` 接到物理模型。下例使用 MRDF 中的实际变量名。框架会将 `flangeSpeed1` 至 `flangeSpeed6` 解析成 `shape=(6,)`、`unit="rad/s"` 的一组观测。每个受力端口仍单独对应一根转子轴。

```python
inputs = {
    "flange_angle": ac.InputPort("flangeAngle", source="sensor.flange_angle"),
    "flange_speed": ac.InputPort("flangeSpeed", source="sensor.flange_speed"),
    "flange_acceleration": ac.InputPort("flangeA", source="sensor.flange_acceleration"),
}
outputs = {}
for i in range(1, 7):
    inputs[f"axis{i}.position"] = ac.InputPort(f"motorPhi{i}")
    inputs[f"axis{i}.velocity"] = ac.InputPort(f"motorw{i}")
    outputs[f"axis{i}.torque"] = ac.OutputPort(f"motorTau{i}")
```

`flange_measurements.signals(state)` 读取已接受的机械输入帧。首帧加速度须来自有效的初始条件。转子运动可以来自本次耦合试算的快照。测量缺失、长度错误或包含非有限值会中止本次试算。用户无法用 `set_actuator` 覆写测量。前三轴的独立转子与弹性传动保留在机械模型中，后三轴按有符号齿轮比投影一次。各轴零位由设备装配或适配器处理。

### 外部阀指令控制的双缸模型

```python
hydraulics = builder.add_actuator(
    model=hydraulic_drive,
    timestep=0.00005,
    transmissions={
        "lift": ac.PointToPoint(lift_base, lift_rod, zero_length=lift_zero),
        "pitch": ac.PointToPoint(pitch_base, pitch_rod, zero_length=pitch_zero),
    },
)
model = builder.finalize()
control = model.control()
control.set_actuator(hydraulics, lift_valve=0.4, pitch_valve=0.1)
```

两路阀输入使用 `source="command"`。自动控制版本可改用 `controller.lift_valve` 和 `controller.pitch_valve`，保留同一套安装点和传动。示例假设阀指令在设备声明范围内。

旧 `BulldozerHydIntervalMacro.mrdf` 的每个 50 µs 步接收 14 个数。时间量为 `segmentStart` 和 `inverseDuration`。两缸各读中点与终点的位置和速度，共八项。两路阀各读起点和终点，共四项。[示例中的 pack_interval](../../examples/newton_style/interval_hydraulics.py) 从模型时钟和 `dt` 得到时间量，示例采用阀指令保持。复现变化的阀曲线时，适配器须给出真实的两个端值。

```python
inputs = {
    "start": ac.InputPort("segmentStart", unit="s", source="time"),
    "pitch.mid_position": ac.InputPort("pitchPosMid", source="motion.position", at=0.5),
    "pitch.mid_velocity": ac.InputPort("pitchVMid", source="motion.velocity", at=0.5),
    "pitch.position": ac.InputPort("pitchPosEnd"),
    "pitch.velocity": ac.InputPort("pitchVEnd"),
}
```

`at` 是一个物理模型步内的相对时刻，0 表示步首，1 表示步末。省略时沿用原先传入的运动。400 µs 通信段内，八个液压步依次读取 25/50、75/100 直到 375/400 µs 的运动。每个时刻先插值机械构型，再计算该构型下的传动位置与速度。同一时刻只采样一次。最终载荷仍按原来的出力交换规则投影。

未配置运动预测时保持当前运动。手动分步也可以调用 `drive.step(end, control, current, output, dt=h, motion_at=sample)`，其中 `sample(fraction)` 返回基于同一机械输入帧的快照。若预测区间覆盖不到所请求的历史时刻，当前调度会明确报错，需提供足够的运动历史或调整通信点。

### 根据因果方向选择组件角色

另一份 `fullrobot_1119.mrdf` 的 `u1…u6` 接收力矩，返回关节角、角速度及末端位置。它应按机械参与者接入。仅返回规定运动的文件需要机械求解器提供运动约束接口。两类文件都不能冒充输出力矩的电机。

## 6. 步进与数据可见性

**独立时钟由组件持有，驱动统一安排本次调用中到期的计算。** `Control` 负责用户写入，`Actuator.State` 持有模型与控制器各自的记忆、时钟、有效输出、传感器历史和延迟队列。每次重试都从对应的已接受状态出发。

### 用户手动推进

```python
# 单步示意，motor 与 mechanics 已设置各自的步长
motor.step(state_in, state_out, control)
# 这里可以读写待传给机械端的 control.joint_f 和 control.site_f
result = mechanics.step(state_in, state_out, control)
if result.status is sim.StepStatus.ACCEPTED:
    state_in, state_out = state_out, state_in
```

这段沿用现有分步接口，示例假定双方各一步到达同一交换点。用户可以在两个步骤之间读取和修改载荷。手动调用 `motor.step` 推进一次模型步，同时处理这段时间内到期的控制器更新。模型和机械步长不同的场景可以使用[独立缓冲](independent-stepping.md)连续推进多个驱动子步，或选择联合调度。用户只推进驱动与机械两个对象，无需另推一次内部控制器。

### 交给联合调度器

下面承接四轴电驱示例。`SolverCoupled` 只接收已注册的驱动及机械求解器。驱动内部的控制器和物理模型都通过这台驱动参与调度。已经手动推进的候选不能再交给联合调度器重复执行。

```python
from phymeo import coupling, sim
from phymeo.sim.solvers import SolverCoupled

state_in, state_out = model.state(), model.state()
control = model.control()
# mechanics 已配置 1 ms，示例使用段初力矩和保持的运动
solver = SolverCoupled(mechanics, [drive], method=coupling.Jacobi())

for _ in range(steps):
    result = solver.step(state_in, state_out, control)
    if result.status is not sim.StepStatus.ACCEPTED:
        raise RuntimeError(result.reason)
    state_in, state_out = state_out, state_in

    sample = state_in.actuator(drive)
    duty = sample.outputs["controller.duty"]
    voltage = sample.outputs["bus_voltage"]
    torque = sample.ports["left_wheel"].effort
```

`outputs["controller.duty"]` 给出最近一次控制采样的输出。模型遥测保留原键。`sample.time` 是最后一个已完成的模型步的时间。指定控制周期时，`sample.controller_time` 记录采样时刻。跟随模型步时记录完成时间。首次采样前及没有控制器时该时间为 `None`，没有对应的控制器输出键。

`Jacobi()` 可以不带预测器。复现双轮车的预测反馈需另外选择匹配四轴运动的预测器、插值和预热规则。`Explicit`、`GaussSeidel`、`Jacobi` 和 `FixedPoint` 决定系统之间的交换顺序与试算方式。更换算法不改变文件变量绑定。完整规则见[耦合设计](coupling-design.md)。

### 双轮车的一个 1 ms 通信区间

| 时刻 | 以段初力矩交换时各组件做什么 |
| --- | --- |
| 初始化 | 创建记忆，不调用推进。首次反馈取控制器输入的 `default` 值，默认零。需要初始电压时显式填写 |
| `tₙ` | 读取段初机械测量与已完成电驱步的母线电压，执行一次控制采样，锁存十路占空比。Jacobi 同时锁存段初力矩 |
| 区间内 | 电驱以 125 µs 走八步，保持十路占空比。每个微步读取算法提供的四轴运动。机械侧以段初力矩走 1 ms |
| `tₙ₊₁` | 机械步接受后一起发布控制器和模型候选状态。下一次控制采样在下一段开始时执行 |

指定周期时按左闭右开区间 `[tₙ, tₙ₊₁)` 采样。适配器返回本次采样立刻有效的命令与下次所需的记忆。只在区间末产生新输出的引擎，适配器须保留上一有效命令并在下一次采样时发布新值。

### 其他步长和反馈规则

- `controller.timestep` 缺省时跟随物理模型，保持普通 PID 的调用方式。物理模型沿用 `add_actuator(timestep=...)` 或 `ExternalModel.fixed_dt`。后端已规定固定周期时直接继承，冲突时指出两个来源。`SolverCoupled.step(dt=...)` 表示通信时长。
- 电机每步保持步首控制值。控制器慢时，电机仍按自身周期更新出力。控制器快时，同一电机步内的后续采样会更新控制器记忆和最新输出，供下一电机步使用。若希望每次控制变化都影响电机，请相应减小电机步长。联合调度时即使本段没有完成电机步，控制器仍可更新。
- `sensor.*` 读取本轮机械输入帧，`motion.*` 可以使用试算运动。`model.*` 读取控制采样前最近完成的模型样本。同一模型步内的多次控制采样共用这份反馈。当前接口不会自动求解同一时刻的信号代数环。
- 调度器区分外部调用周期和引擎内部积分微步。若引擎一次调用自行完成八个微步，调度器只调用一次。机械引擎不能到达指定通信点时提前报告。

### 从模型出力追踪到机械载荷

| 关心的量 | 读取位置或建议接口 |
| --- | --- |
| 模型原始请求、保护后的端口出力 | `state.actuator(drive).ports[name].requested_effort` 和 `.effort`，单轴保留简写 |
| 耦合算法实际选用的值、样本时刻与来源 | 步进结果的耦合诊断，按世界、实例和端口查询。允许自定义算法在投影前修改单个端口 |
| 投影后等待机械侧消费的载荷 | 手动推进之间或 `exchange` 内的 `control.joint_f`、`control.site_f` |
| 机械侧最终接收的驱动力 | 求解器的已接受观测，标明原生驱动、叠加项和机械侧限幅 |

两个驱动共用一个关节时，按端口替换其中一个出力后再累加。预测值与区间平均值不得覆盖设备真实末值。对变化的几何传动，平均载荷需要逐样本投影并按时间加权。黑盒仅提供末值时，不能据此声称已取得内部积分的精确冲量。

## 7. 执行后端与状态恢复

**已实现的接口**　纯计算后端使用 `ExternalBackend` 或 `FileAdapter`。能够保存并完整恢复定长数值状态的文件引擎可继承 `CheckpointAdapter`。控制器与物理模型均可使用该适配器。[会话契约](actuator-models.md#可恢复文件引擎)包含初始化、恢复、推进、保存候选状态和归还会话。旧 RobotR3 CUDA 桥接层中的 `drive_set_initial` 仅能证明有初始化入口。接入前须另外确认任意步恢复能力。

**后续目标**　以下内容涉及统一管理引擎资源、不可逆步进及提前终止。

组件声明选择物理实现和可用执行方式。内置组件默认由框架选择可用的 Host 或 NativeTYX 实现。外部组件各自指定资源和适配器，两份 MRDF 可以有不同周期和独立会话。Host 可以负责调度 GPU 外部引擎。用户无需为同一外部组件重复指定一个 Host 后端。

- 冻结的模型保存声明与绑定。运行时按仿真实例、世界、驱动及其组件持有独立状态和外部会话。设备批处理不改变逻辑实例。复制 `State` 不自动复制外部引擎。初始读回、按世界重置、销毁和失败清理都要覆盖控制器和驱动。
- 保留现有可重放的 `evaluate(inputs, memory, dt)` 路径。另为持久实例接入初始化、推进、实际到达时间、读回和释放。`Capabilities` 逐实例说明是否可变步、子步、保存、恢复、试算、回退、重置及提供方向导数或雅可比。声明为真必须有可调用的操作。
- 试算可以通过无副作用重算、原生待提交试算或完整检查点恢复实现。每一轮都从同一接受点开始，恢复控制器积分、延迟队列、设备记忆和时钟。只依赖段初值的控制输出可冻结复用。收敛后只提交一次，只用接受的数据更新预测器。
- 缺少恢复能力的引擎可以参与允许不可逆推进的算法。需要重算却无法恢复时，在首步前列出具体参与者和缺失操作。中途提前结束、部分推进或进度未知时，保留实际到达时间和重置要求。清空待传载荷不能回退外部引擎。

## 8. 接入顺序与验收

### 现有代码怎样演进

| 现有位置 | 目标变化 |
| --- | --- |
| `ModelBuilder.add_actuator`、`Actuator.__post_init__` | 保留参数与返回值。删除按命名端口一律拒绝控制器、传感器、保护和供能的分支。按模型、端口和所选后端的实际能力校验 |
| `ActuationPlan.compile` | 将单轴简写转换为默认机械端口。按实例解析每项来源，生成从命令、运动、测量及组件输出到目标输入的索引。设备更换文件变量名只影响文件映射 |
| `Control.set_actuator`、`Control.set_position` | 统一检查可写字段。单一命令继续使用现有 `PDCommand`、`DutyCommand` 等类型。混合输入按编译结果分派，分别保存 PID 目标和用户使能，更新其中一个不清空另一个 |
| `Actuator.initialize`、`Actuator.evaluate` | 保留内置控制器的标量计算入口。命名端口与单轴执行相同的测量、控制、供能、模型求值和保护阶段。先收齐所有模型输入，整台设备求值一次，再按端口投影。控制器得到的是测量，模型得到的是该步选用的物理运动 |
| `Actuator.step`、`Actuator.State` | 记录各组件上次有效样本与下一到期时刻。嵌套控制器的外部会话和模型会话分别验证能力。需要重算时，逐一检查本轮真正会推进的组件，避免只检查电机后端 |

### 分阶段验收

| 顺序 | 修改位置 | 通过条件 |
| --- | --- | --- |
| 1 | [物理描述](../../src/phymeo/actuation/models/descriptor.py)、[注册表](../../src/phymeo/actuation/models/registry.py)、[执行器](../../src/phymeo/actuation/actuator.py) | 单轴与命名轴可装相同 PID、传感器和保护。变更文件别名仍可复用描述。PID 写电压且用户能单独写使能 |
| 2 | [构建器](../../src/phymeo/sim/_builder.py)、[内部执行计划](../../src/phymeo/actuation/system.py)、[控制器](../../src/phymeo/actuation/controllers/base.py)、[状态与命令](../../src/phymeo/sim/_buffers.py) | 一次注册组合两份外部模型。用户仅能写公开目标。重复写入、未绑定测量、错误单位、通道歧义和未解环路在推进前可定位 |
| 3 | [外部适配](../../src/phymeo/backends/external/__init__.py)、[能力](../../src/phymeo/core/capabilities.py)、[联合调度](../../src/phymeo/sim/_solver_coupled.py) | 两个后端独立初始化。每个 1 ms 段观察到一次控制更新、八个电驱步和一个机械步。覆盖不整除周期、拒步、提前终止、世界隔离 |
| 4 | [出力交换](../../src/phymeo/coupling/effort.py)、[反馈与传动](../../src/phymeo/actuation/transmissions/coordinates.py)、[机械发布](../../src/phymeo/sim/_publication.py) | 六轴的法兰观测与转子受力点分离。共享双缸每步只求值一次。调换端口顺序或执行批次后命名连接仍正确 |
| 5 | [TYX 后端](../../src/phymeo/actuation/backends/native_tyx.py)、观测、训练与记录 | 支持的组件组合可批量执行。上层命令和观测布局保持稳定。未支持的组合明确报告限制 |

额外检查两个边界。将同一个控制器配置挂到两台驱动上，只重置其中一台，另一台的积分、时钟和输出不变。将控制周期设为 0.3 ms、模型步长设为 0.5 ms，连续走三个 1 ms 区间。含零时刻在内应有十次控制采样、六次模型更新，拒步后重试不能多更新一次。

先用内存模型验证以上通用条件，再接文件回归。设备特有的通道名、零点、齿比、预测公式和阀指令记录留在设备声明或应用适配中。独立电池或液压网络的守恒方程需要物理模型或专用求解器，单向信号连接只负责传值。
