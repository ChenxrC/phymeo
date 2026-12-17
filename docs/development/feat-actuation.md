# feat(actuation) 多端口执行器、独立时钟与联合步进

同一个关节可以使用理想驱动、内置直流电机或用户提供的黑盒模型。用 `builder.add_actuator()` 绑定驱动，用 `control` 下发命令，机械步接受后通过 `state.actuator(handle)` 读取电流、力矩和其他输出。

**快速运行**　从仓库根目录执行以下命令。四个 Host 示例依次展示电机模型、独立周期的双轴控制器、双缸区间输入、压力推杆和丝杠。

```shell
python -m pip install -e .
python examples/newton_style/external_actuator.py
python examples/newton_style/external_controller.py
python examples/newton_style/interval_hydraulics.py
python examples/newton_style/transmissions.py
```

## 本次改动

**完整案例**　[四个可运行示例](../../examples/coupling/README.md)展示独立求解器交换、RobotR3 六轴驱动、推土机双缸均力预测和 DualWheel 双 MRDF 控制回路。可使用 `--csv` 同时查看驱动端口末值与机械实际施力。复杂 XML 由案例内的 MuJoCo CPU 适配器积分。

**多世界复制**　`builder.replicate` 把各机械端口、关节和安装点重新绑定到目标世界。各副本独立维护控制输入与驱动历史，局部重置只影响指定世界。

**独立时钟**　电机在 `builder.add_actuator(..., timestep=0.0002)` 注册更新周期。外部驱动自动采用 `ExternalModel.fixed_dt`。机械求解器单独配置 `timestep=0.001`。默认联合步 `solver.step(a, out, control)` 走五个电机步和一个机械步。指定 `dt=0.002` 则在支持区间推进的机械后端走十个电机步和两个机械步，段末发布一次。旧的 `actuator_dt` 可为未设置周期的驱动提供兼容配置。

**联合步进**　[SolverCoupled 与预测器](../architecture/coupled-stepping.md) 支持 `GaussSeidel`、`Jacobi`、`FixedPoint`。串行和迭代可选 `average_effort=True`。Jacobi 在段初冻结载荷，允许独立设置运动与出力预测器。[可运行示例](../../examples/newton_style/coupled_drive.py) 使用同一台机械臂比较五种配置。

**独立驱动状态**　`motor.state(state_in)` 从当前机械帧提取可独立推进的电机历史。`motor.step(mechanical_state, control, motor_in, motor_out, dt=h)` 支持用真实机械帧或预测快照试算。重复传入同一个电机初态可重算同一区间，交换电机缓冲区可连续推进。机械求解器仍只接受正式输入帧。原有三位置参数的调用方式继续支持。

**接口变更**　调用 `drive.step` 更新驱动，调用 `solver.step` 推进机械系统。两者可以采用不同步长，每次机械步前可以更新任意驱动零次、一次或多次。未更新的驱动沿用上一次已接受的端口出力，初始为零。机械求解器负责提交与回滚，无需用户创建 `ActuationSystem`。详见[驱动步长和机械步长](../architecture/independent-stepping.md)。

| 能力 | 使用方式 |
| --- | --- |
| 关节驱动与执行器分层 | `model.joint_target_mode(joint)` 按关节通道和增益报告机械侧模式。PID 的 `output` 表示送给电机的信号，控制器输出和机械模式可以不同。 |
| 组件组合 | `add_actuator()` 返回已绑定的 `Actuator`，`state.actuator()` 返回对应帧的 `Actuator.State`。`finalize()` 编译传动、命令、传感器、模型和后端，提前检查信号和机械端口。 |
| [传动库](../architecture/transmissions.md) | 关节传动绑定一个或多个关节。[两点传动与绳索](../architecture/site-point-to-point.md)绑定安装点，单独装配点载荷，支持被动关节。 |
| 电机与限制 | 内置 `DCMotor` 支持占空比、反电动势和电流限幅。`FixedGear` 双向换算运动与出力。内置电机跟随模型设备使用 TYX。 |
| 外部模型 | `ExternalModel` 绑定物理类型、机械端口、变量和适配器。`ModelRegistry` 可以按类型和版本复用描述。单个机械端口可以映射到多个关节，一个物理模型也可以声明多个分别连接传动的机械端口。 |
| [MRDF 原生执行](../architecture/mrdf.md) | `actuation.MRDF(path)` 为驱动和控制器加载 MWS 模型。支持单精度、双精度、固定子步、拒步重放和显式释放。保留 `adapter=` 扩展入口。详见[四轴示例](../../examples/newton_style/mrdf_actuator.py)和[跨引擎验证](../../tests/sim_v1/test_mrdf_native.py)。 |
| 端口推断 | `InputPort`、`OutputPort` 的 `unit` 和 `shape` 可分别省略。从适配器、FMU、MRDF、已连接的信号和默认值中补齐。保留显式定义与冲突检查。参见[信号单位与形状](../architecture/actuator-models.md#信号单位与形状)和[推断测试](../../tests/sim_v1/test_port_inference.py)。 |
| 控制器 | `controller=` 可传 PD、PID 或 `ExternalController`。控制周期可独立设置，命名输入按 `source` 绑定。`state.actuator(drive).outputs["controller.duty"]` 可读最近一次占空比。 |
| 状态管理 | `Delay` 和模型记忆按模型步更新，PID 积分按控制周期更新，随机械帧提交。机械步拒绝时保留输入帧，重试不会多积分一次。 |
| [后端能力声明](../architecture/actuator-models.md#后端能力声明) | `drive.capabilities` 返回绑定模型的有效能力。文件适配器可通过 `capabilities_for(resource)` 区分同一格式下的不同模型。 |

## 架构

下图按职责排列。`Signals` 和 `Ports` 为逻辑分组，Python 类型分别通过 `phymeo.actuation.Signal` 和 `phymeo.actuation.InputPort` 等名称导入。`ActuationPlan` 通过 `model.actuation` 访问。

```text
PhyMeo
│
├── Simulation
│   ├── ModelBuilder
│   ├── Site
│   ├── State
│   ├── Control
│   └── JointTargetMode            新增
│
├── Actuation
│   ├── Actuator
│   │   └── State
│   │       ├── time、controller_time
│   │       ├── outputs            包含 controller.<名称>
│   │       └── ports[name]        PortState
│   ├── Actuator.step
│   ├── ActuationPlan              内部编译数据
│   │
│   ├── Signals                    新增
│   ├── CommandInterface           新增
│   │   └── Delay
│   ├── Controllers
│   │   ├── PD
│   │   ├── PID
│   │   └── ExternalController
│   │
│   ├── Models
│   │   ├── ActuatorModel
│   │   ├── IdealMotor
│   │   ├── DCMotor
│   │   ├── ModelDescriptor        mechanical_port 或 mechanical_ports
│   │   ├── ModelRegistry          新增
│   │   └── ExternalModel          新增
│   │
│   ├── Ports                      新增
│   │   ├── InputPort
│   │   ├── OutputPort
│   │   ├── RotationalPort
│   │   ├── TranslationalPort
│   │   └── PortMapping
│   │
│   ├── Transmissions
│   │   ├── Direct / FixedGear / FixedTransmission
│   │   ├── PointToPoint / Tendon
│   │   ├── Screw / RackPinion / SliderCrank
│   │   ├── Differential
│   │   └── Custom (Transmission)
│   ├── Sensors
│   ├── Limits
│   ├── Power
│   ├── EffortMode                 新增
│   │
│   └── Backends
│       ├── Capabilities           新增，执行器与机械后端共用
│       ├── Host
│       ├── NativeTYX
│       ├── ExternalBackend        新增
│       ├── FMI                    可重启的 FMI 2.0 联合仿真或应用适配器
│       ├── MRDF                   内置 MWS 单精度和双精度后端
│       └── CustomDLL              接口
│
├── Coupling
│   ├── Algorithms
│   │   ├── CouplingAlgorithm
│   │   ├── GaussSeidel           先驱动后机械，可选时间平均载荷
│   │   ├── Jacobi                段初固定双方输入，可选独立预测
│   │   ├── Explicit              兼容原有交换配置
│   │   └── FixedPoint
│   ├── Predictors
│   │   ├── Predictor
│   │   ├── Constant
│   │   ├── Linear
│   │   └── DMDc
│   ├── Interpolation
│   │   ├── Linear
│   │   └── Hermite
│   └── Relaxation
│       └── Aitken
│
└── Solvers
    ├── SolverCoupled              组合已创建的机械求解器和驱动器
    ├── SolverArticulation         host_robot 支持只读试算
    ├── SolverPhyCore              显式耦合
    └── …
```

## 调用示例

### 1. 关节位置控制与两阶段步进

下例使用仓库自带的机械臂和理想出力模型。用户输入关节目标角 0.08 rad，传动比 8 对应电机轴目标角 0.64 rad。静止起步时，PD 请求 1.28 N·m，限幅后轴力矩为 1 N·m，关节收到 8 N·m。

```python
from pathlib import Path
from phymeo import actuation as ac, sim

builder = sim.ModelBuilder(gravity=(0, 0, 0))
arm = builder.add_urdf(Path(sim.__file__).with_name("arm.urdf"))
joint = builder.lookup(arm, "joint", "yaw")
drive = builder.add_actuator(
    joint=joint,
    controller=ac.PD(kp=2, kd=0.1, output=ac.Signal.EFFORT),
    model=ac.IdealMotor(),
    transmission=ac.FixedGear(ratio=8),
    limits=ac.EffortLimit(max_effort=1),
)

model = builder.finalize()
a, out, control = model.state(), model.state(), model.control()
control.set_position(drive, 0.08)
with sim.solvers.SolverArticulation(model) as solver:
    drive.step(a, out, control, dt=0.001)
    result = solver.step(a, out, control, dt=0.001)
    if result.status is not sim.StepStatus.ACCEPTED:
        raise RuntimeError(result.reason)
    sample = out.actuator(drive)
    print(sample.requested_effort, sample.effort, out.drive_effort[0])
```

### 2. PID、直流电机与显式步进

安装项目的可选 TYX 依赖后，运行[完整直流伺服示例](../../examples/newton_style/dc_servo.py)。CPU 首次运行需要编译内核。CUDA 命令需要可用的 NVIDIA GPU。

```shell
python -m pip install -e ".[actuation-tyx]"
python examples/newton_style/dc_servo.py --device cpu
python examples/newton_style/dc_servo.py --device cuda:0
```

```python
from pathlib import Path
from phymeo import actuation as ac, sim

builder = sim.ModelBuilder(gravity=(0, 0, 0))
arm = builder.add_urdf(Path(sim.__file__).with_name("arm.urdf"))
joint = builder.lookup(arm, "joint", "yaw")
servo = builder.add_actuator(
    joint=joint,
    controller=ac.PID(kp=1, ki=0.4, kd=0.08, integral_max=0.035,
                      output=ac.Signal.DUTY),
    model=ac.DCMotor(kt=0.2, resistance=2.0, supply_voltage=24.0),
    transmission=ac.FixedGear(ratio=8),
    limits=ac.CurrentDutyLimit(max_current=4, max_duty=0.85),
)

dt = 0.001
model = builder.finalize(device="cpu")
state_in, state_out = model.state(), model.state()
control = model.control()

with sim.solvers.SolverPhyCore(model, timestep=dt, use_mujoco_tyx=True) as solver:
    for step in range(10):
        control.set_position(servo, 0.08 if step < 5 else -0.04)
        servo.step(state_in, state_out, control, dt=dt)
        result = solver.step(state_in, state_out, control, dt=dt)
        if result.status is not sim.StepStatus.ACCEPTED:
            raise RuntimeError(result.reason)
        state_in, state_out = state_out, state_in
        sample = state_in.actuator(servo)
        torque = solver.observe_joint_effort(state_in, joint).drive
        print(step, sample.outputs["motor_current"], sample.effort, torque)
```

首步的三个读数约为 4 A、0.8 N·m、6.4 N·m。两个 `step` 共用一对状态缓冲区和同一个控制对象，可分别指定步长。例如把上面的 `servo.step` 放进 `for _ in range(10)`，每次传 `dt=dt / 10`，机械步仍传 `dt=dt`。每个驱动器只贡献最后一次出力，历史在机械步接受时一起提交。`command_interface=ac.Delay(steps=2)` 表示延迟两个驱动子步。参见[独立步长与慢速驱动保持](../architecture/independent-stepping.md)。

### 3. 用户定义电机与端口映射

这个内存适配器接收电压和轴速，返回轴力矩与电流。`control.set_actuator` 只写命令端口，真实轴速由 PhyMeo 每步提供。

```python
from pathlib import Path
from phymeo import actuation as ac, sim

class MotorAdapter(ac.ExternalBackend):
    capabilities = ac.Capabilities(
        variable_dt=True, substepping=True, trial_step=True, rollback=True, reset=True
    )

    def evaluate(self, inputs, memory, dt):
        current = (inputs["motor.V"] - 0.2 * inputs["shaft.w"]) / 2.0
        return ac.ExternalResult({"shaft.tau": 0.2 * current, "motor.I": current})

motor = ac.ExternalModel(
    type_id="electrical.dc_motor",
    mechanical_port=ac.RotationalPort(),
    backend=MotorAdapter(),
    inputs={
        "voltage": ac.InputPort("motor.V", unit="V"),
        "velocity": ac.InputPort("shaft.w", unit="rad/s", source="motion"),
    },
    outputs={
        "effort": ac.OutputPort("shaft.tau", unit="N*m"),
        "motor_current": ac.OutputPort("motor.I", unit="A"),
    },
)
builder = sim.ModelBuilder(gravity=(0, 0, 0))
arm = builder.add_urdf(Path(sim.__file__).with_name("arm.urdf"))
joint = builder.lookup(arm, "joint", "yaw")
drive = builder.add_actuator(joint=joint, model=motor, transmission=ac.FixedGear(ratio=8))
model = builder.finalize()
assert drive.capabilities.rollback and not drive.capabilities.checkpoint
a, out, control = model.state(), model.state(), model.control()
control.set_actuator(drive, voltage=9.6)
with sim.solvers.SolverArticulation(model) as solver:
    drive.step(a, out, control, dt=0.001)
    result = solver.step(a, out, control, dt=0.001)
    if result.status is not sim.StepStatus.ACCEPTED:
        raise RuntimeError(result.reason)
    print(dict(out.actuator(drive).outputs))
```

预期电流约为 4.8 A，轴力矩约为 0.96 N·m。需要闭环和累计铜耗时，参考[带历史状态的电机示例](../../examples/newton_style/external_actuator.py)。外部模型若已包含控制器和减速器，向其输出轴直接挂接关节，避免重复控制和传动换算。

### 4. 一个模型同时连接液压缸与旋转轴

[完整示例](../../examples/newton_style/multiport_actuator.py)将[共享压力的 Modelica 模型](../../examples/newton_style/SharedHydraulicDrive.mo)注册一次。端口名由模型作者声明，单步中各端口一起采样、求值和提交。具体导出方法与适用条件见[接入指南](../architecture/actuator-models.md#运行-openmodelica-示例)。

```python
drive = builder.add_actuator(
    model=drive_model,
    transmissions={
        "lift": ac.PointToPoint(base_pin, boom_pin, zero_length=0.5),
        "swing": ac.FixedGear(yaw, ratio=2),
    },
)
model = builder.finalize()
a, out, control = model.state(), model.state(), model.control()
control.set_actuator(drive, lift_valve=0.6, swing_valve=0.4)
with sim.solvers.SolverArticulation(model) as solver:
    drive.step(a, out, control, dt=0.001)
    sample = out.actuator(drive)
    print(sample.ports["lift"].effort, sample.ports["swing"].effort)
    print(sample.outputs["pump_pressure"], control.joint_f, control.site_f)
    result = solver.step(a, out, control, dt=0.001)
    if result.status is sim.StepStatus.ACCEPTED:
        a, out = out, a
```

## 迁移与能力边界

能力声明默认全假。读取 `drive.capabilities.trial_step` 和 `drive.capabilities.rollback` 可以判断驱动是否声明支持试算与丢弃。机械端应查询实际参与耦合的求解器。`SolverPhyCore.step()` 在成功时直接发布状态。需要迭代时，用 `trial_step()` 暂存候选，再用 `commit()` 接受或用 `rollback()` 丢弃。回退仅针对待提交的候选，不能恢复更早的已接受帧。详见[各层的回退能力](../architecture/independent-stepping.md#各层的回退能力)。

- 原有 `set_drive`、`set_joint_targets` 继续服务内置关节驱动。同一自由度挂接执行器前，将旧式 PD 增益设为零。
- `motor=` 和 `model=` 都可用于注册物理模型，二者选一个。原 `output_space="duty"` 可继续使用，新代码推荐 `output=ac.Signal.DUTY`。控制器输出单位要和模型命令匹配。
- `result.accepted` 返回逐世界布尔元组。检查整步结果时使用 `result.status`。`REJECTED` 保留原输入帧，`UNKNOWN` 需要重置求解器并重新获取缓冲区。
- 当前为显式求值，`EffortMode.IMPLICIT` 尚未接入。`FMI.restartable` 使用可选的 FMPy，要求模型能够通过参数恢复全部运行状态。内置 `MRDF` 通过确定性重放恢复，其他 FMU 和 `CustomDLL` 需应用提供可重放的 `FileAdapter`。
- 可重放适配器通过 `initial_memory()` 和 `ExternalResult.memory` 传递数值状态。多次尝试同一步时，适配器应从传入的记忆开始计算。

## 开发与验证

- [执行器使用说明](../architecture/actuation.md) · [模型描述与黑盒接入指南](../architecture/actuator-models.md) · [Newton 迁移与数值对照](../reports/newton-actuation/README.md)
- [端口与黑盒测试](../../tests/sim_v1/test_actuator_ports.py) · [步进与拒步测试](../../tests/sim_v1/test_actuation_step.py)

```shell
python -m pytest -q tests/sim_v1/test_backend_capabilities.py tests/sim_v1/test_actuation.py tests/sim_v1/test_actuation_step.py tests/sim_v1/test_actuator_ports.py tests/sim_v1/test_newton_actuation.py
```
