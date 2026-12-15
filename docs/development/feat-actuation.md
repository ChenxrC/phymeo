# feat(actuation) 执行器组件、TYX 电机与外部模型接口

同一个关节可以使用理想驱动、内置直流电机或用户提供的黑盒模型。用 `builder.add_actuator()` 绑定驱动，用 `control` 下发命令，机械步接受后通过 `state.actuator(handle)` 读取电流、力矩和其他输出。

**快速运行**　从仓库根目录执行以下命令。第一个示例使用 Host 和内存中的电机模型，无需 TYX 或外部文件。

```shell
python -m pip install -e .
python examples/newton_style/external_actuator.py
```

## 本次改动

| 能力 | 使用方式 |
| --- | --- |
| 关节驱动与执行器分层 | `model.joint_target_mode(joint)` 按关节通道和增益报告机械侧模式。PID 的 `output` 表示送给电机的信号，控制器输出和机械模式可以不同。 |
| 组件组合 | `Actuator` 保存可复用配置，`ActuatorHandle` 标识一次绑定。`finalize()` 编译传动、命令、传感器、模型和后端，提前检查信号和机械端口。 |
| 电机与限制 | 内置 `DCMotor` 支持占空比、反电动势和电流限幅。`FixedGear` 双向换算运动与出力。内置电机跟随模型设备使用 TYX。 |
| 外部模型 | `ExternalModel` 绑定物理类型、机械端口、变量和适配器。`ModelRegistry` 可以按类型和版本复用描述。单个机械端口可以映射到多个关节。 |
| 状态管理 | `Delay`、PID 积分和黑盒记忆随已接受的帧推进。机械步拒绝时保留输入帧，重试不会多积分一次。 |

## 架构

下图按职责排列。`Signals` 和 `Ports` 为逻辑分组，Python 类型分别通过 `phymeo.actuation.Signal` 和 `phymeo.actuation.InputPort` 等名称导入。`ActuationPlan` 通过 `model.actuation` 访问。

```text
PhyMeo
│
├── Simulation
│   ├── ModelBuilder
│   ├── State
│   ├── Control
│   └── JointTargetMode            新增
│
├── Actuation
│   ├── Actuator
│   ├── ActuatorHandle
│   ├── ActuationPlan
│   ├── ActuationSystem
│   │
│   ├── Signals                    新增
│   ├── CommandInterface           新增
│   │   └── Delay
│   ├── Controllers
│   │   ├── PD
│   │   └── PID
│   │
│   ├── Models
│   │   ├── ActuatorModel
│   │   ├── IdealMotor
│   │   ├── DCMotor
│   │   ├── ModelDescriptor        新增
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
│   ├── Sensors
│   ├── Limits
│   ├── Power
│   ├── EffortMode                 新增
│   │
│   └── Backends
│       ├── Host
│       ├── NativeTYX
│       ├── ExternalBackend        新增
│       ├── FMI                    接口
│       ├── MRDF                   接口
│       └── CustomDLL              接口
│
└── Solvers
```

## 调用示例

### 1. 关节位置控制与自动步进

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
actuation = ac.ActuationSystem(model)

with sim.solvers.SolverPhyCore(model, timestep=dt, use_mujoco_tyx=True) as solver:
    for step in range(10):
        control.set_position(servo, 0.08 if step < 5 else -0.04)
        actuation.step(state_in, control, dt=dt)
        result = solver.step(state_in, state_out, control, dt=dt)
        if result.status is not sim.StepStatus.ACCEPTED:
            raise RuntimeError(result.reason)
        actuation.commit()
        state_in, state_out = state_out, state_in
        sample = state_in.actuator(servo)
        torque = solver.observe_joint_effort(state_in, joint).drive
        print(step, sample.outputs["motor_current"], sample.effort, torque)
```

首步的三个读数约为 4 A、0.8 N·m、6.4 N·m。显式步进时两个 `step` 要使用相同的输入帧、控制对象和步长。机械求解器复用已准备的出力，接受时同时发布机械帧和执行器记忆，`commit()` 确认该步。需要延迟两个已接受步时，在注册参数中加入 `command_interface=ac.Delay(steps=2)`。

### 3. 用户定义电机与端口映射

这个内存适配器接收电压和轴速，返回轴力矩与电流。`control.set_actuator` 只写命令端口，真实轴速由 PhyMeo 每步提供。

```python
from pathlib import Path
from phymeo import actuation as ac, sim

class MotorAdapter(ac.ExternalBackend):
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
a, out, control = model.state(), model.state(), model.control()
control.set_actuator(drive, voltage=9.6)
with sim.solvers.SolverArticulation(model) as solver:
    result = solver.step(a, out, control, dt=0.001)
    if result.status is not sim.StepStatus.ACCEPTED:
        raise RuntimeError(result.reason)
    print(dict(out.actuator(drive).outputs))
```

预期电流约为 4.8 A，轴力矩约为 0.96 N·m。需要闭环和累计铜耗时，参考[带历史状态的电机示例](../../examples/newton_style/external_actuator.py)。外部模型若已包含控制器和减速器，向其输出轴直接挂接关节，避免重复控制和传动换算。

## 迁移与能力边界

- 原有 `set_drive`、`set_joint_targets` 继续服务内置关节驱动。同一自由度挂接执行器前，将旧式 PD 增益设为零。
- `motor=` 和 `model=` 都可用于注册物理模型，二者选一个。原 `output_space="duty"` 可继续使用，新代码推荐 `output=ac.Signal.DUTY`。控制器输出单位要和模型命令匹配。
- `result.accepted` 返回逐世界布尔元组。检查整步结果时使用 `result.status`。`REJECTED` 保留原输入帧，`UNKNOWN` 需要重置求解器并重新获取缓冲区。
- 当前为显式求值，`EffortMode.IMPLICIT` 尚未接入。`FMI`、`MRDF`、`CustomDLL` 需要应用提供可重放的 `FileAdapter`，仓库没有随附对应的文件运行库。
- 可重放适配器通过 `initial_memory()` 和 `ExternalResult.memory` 传递数值状态。多次尝试同一步时，适配器应从传入的记忆开始计算。

## 开发与验证

- [执行器使用说明](../architecture/actuation.md) · [模型描述与黑盒接入指南](../architecture/actuator-models.md) · [Newton 迁移与数值对照](../reports/newton-actuation/README.md)
- [端口与黑盒测试](../../tests/sim_v1/test_actuator_ports.py) · [步进与拒步测试](../../tests/sim_v1/test_actuation_step.py)

```shell
python -m pytest -q tests/sim_v1/test_actuation.py tests/sim_v1/test_actuation_step.py tests/sim_v1/test_actuator_ports.py tests/sim_v1/test_newton_actuation.py
```
