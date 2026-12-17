# 驱动器和机械系统使用不同步长

要让框架调度驱动子步、运动预测或迭代，请使用 [SolverCoupled 与预测器](coupled-stepping.md)。本页说明如何直接调用两侧的步进接口。

`motor.step` 推进电机，`solver.step` 推进机械系统。两个调用通过同一个 `control` 传递载荷。每个驱动器的步长和调用次数由调用者决定。框架不要求步长相等、成整数倍或累计时间自动对齐。

注册电机时设置 `timestep=0.0002`，创建机械求解器时设置 `timestep=0.001`，就能在两侧的 `step` 中省略 `dt`。外部驱动可直接继承 `ExternalModel.fixed_dt`。独立步进时，要完成 1 ms 的同步区间，可以手动调用五次 `motor.step(state_in, state_out, control)`，再调用一次 `solver.step(state_in, state_out, control)`。两侧可分别读取 `motor.timestep` 与 `solver.timestep`。

| 目的 | 调用 | 再调用一次时从哪里开始 |
| --- | --- | --- |
| 自动接续电机子步 | `motor.step(state_in, state_out, control, dt=h)` | 接续本轮最新候选，保持步首机械运动 |
| 指定机械运动和电机初态 | `motor.step(mechanical_state, control, motor_in, motor_out, dt=h)` | 始终从传入的 `motor_in` 开始 |

## 独立电机状态与运动预测

已注册的电机通过 `motor.state(state_in)` 取得当前帧的电机历史。`motor.state(model)` 从模型初值开始。`motor.state()` 可分配空输出缓冲区，首次用作输入时从模型初值开始。电机状态中包含本地时间、传感器、控制器、命令延迟、供能和物理模型记忆。机械位置和速度单独从第一个参数读取。

下例假设已创建关节机械模型、驱动器、求解器和控制命令。只需要真实运动时直接传入 `state_in`。完整的外部电机用例见 [external_actuator.py](../../examples/newton_style/external_actuator.py)。

```python
motor_in = motor.state(state_in)
motor_out = motor.state()

for step in range(100):
    motor.step(state_in, control, motor_in, motor_out, dt=0.0005)
    print(motor_out.time, motor_out.effort, control.joint_f)
    result = solver.step(state_in, state_out, control, dt=0.001)
    if result.status is not sim.StepStatus.ACCEPTED:
        raise RuntimeError(result.reason)
    motor_in, motor_out = motor_out, motor_in
    state_in, state_out = state_out, state_in
```

需要预测时，可以用当前帧的可写快照提供关节位置和速度。下面用两个等长电机子步替换上例中的一次 `motor.step`。示例的机械系统只含标量关节，采用匀速外推。含自由关节或球关节时要按对应的姿态表示积分，位置和速度数组的长度也可能不同。

```python
mid = motor.state()  # 可在循环外分配并复用
predicted = state_in.snapshot()
motor.step(state_in, control, motor_in, mid, dt=0.0005)
predicted.joint_q[:] = state_in.joint_q + 0.0005 * state_in.joint_qd
motor.step(predicted, control, mid, motor_out, dt=0.0005)
```

- **连续推进**时把上一次输出用作下一次输入。保留区间初始的 `motor_in` 便于整段重试。单个电机可读 `motor_out.effort`、`motor_out.time`，多端口读 `motor_out.ports[name]`，批量执行时用 `batch_out.actuator(motor)` 读取成员。
- **同一区间重算**时保留同一个电机输入，更新预测值后再调用。每次调用读取当时的 `joint_q` 和 `joint_qd`，用同一个构型计算端口运动和载荷投影。同一驱动只保留最近一次载荷，其他未推进的驱动按真实步首构型保持出力。多个端口共享一次模型推进。
- **机械提交**始终传入真实的 `state_in` 和同一个 `control`。独立调用后可直接读取 `motor_out`。机械步接受后，`state_out.actuator(motor)` 也能读到这次提交的样本。只有与该机械帧对应的快照能用于这次预测。
- **拒步和复位**时，`control.clear_actuation()` 仅放弃待传给机械系统的载荷和候选，独立电机缓冲区保留其内容。明确拒步后可以从区间初始电机状态重算。若物理进度未知，按求解器要求恢复，再用 `motor.state(restored_state)` 重新取得对应历史。保留电机输入不能撤销已经提交的机械步。

## 电机走十步，机械走一步

以下代码可直接运行。为便于观察积分，例子用 Host 上的 PID 和理想电机，关节初始角度为零。

```python
from pathlib import Path

from phymeo import actuation as ac
from phymeo import sim

builder = sim.ModelBuilder(gravity=(0, 0, 0))
robot = builder.add_urdf(Path(sim.__file__).with_name("arm.urdf"))
joint = builder.lookup(robot, "joint", "yaw")
motor = builder.add_actuator(
    ac.Actuator(controller=ac.PID(kp=0, ki=100), backend=ac.Host()),
    joint=joint,
)

model = builder.finalize()
state_in, state_out = model.state(), model.state()
control = model.control()
control.set_position(motor, 0.5)

with sim.solvers.SolverArticulation(model) as solver:
    for _ in range(10):
        motor.step(state_in, state_out, control, dt=0.0001)
        sample = state_out.actuator(motor)
        print(sample.time, sample.effort)

    # 可在这里读取或修改 control.joint_f 和 control.site_f
    result = solver.step(state_in, state_out, control, dt=0.001)
    if result.status is not sim.StepStatus.ACCEPTED:
        raise RuntimeError(result.reason)
    state_in, state_out = state_out, state_in

    print(state_in.actuator(motor).time, state_in.time[0])
```

十次调用都从同一个 `state_in` 取得关节位置和速度。积分记忆逐步累积，轴力矩从 0.005 N·m 增至 0.05 N·m。机械步收到末次的 0.05 N·m。只在机械步接受后交换两个状态缓冲区。

## 不同频率和出力传递

| 调用方式 | 结果 |
| --- | --- |
| 一个驱动连续走若干步 | 首次使用已接受的记忆，之后从上一子步继续。每个子步读取当时的命令。内嵌的传感器、PID、供能、模型和 `Delay` 随驱动推进。 |
| 两台驱动作用于同一自由度 | 各自保留最新出力，按各自传动投影后相加。若一台走三步，另一台走一步，最终只有两份贡献。 |
| 一个外部模型有多个端口 | 一次调用推进整个实例，共用时间和内部状态。所有机械端口同时接收反馈、更新出力。 |
| 某台驱动本轮没有调用 | 该驱动的时间和记忆不变。沿用上次已接受的端口出力，首次调用前为零。用当前构型重算传动比和安装点力方向。 |
| 本轮只调用机械求解器 | 所有驱动遵循上一行规则。求解器不会运行控制器或外部模型。 |

例如机械步长取 0.1 ms，驱动每 1 ms 更新一次。下面的循环可替换上例中 `with` 内的步进部分。

```python
for k in range(100):
    if k % 10 == 0:
        motor.step(state_in, state_out, control, dt=0.001)
    result = solver.step(state_in, state_out, control, dt=0.0001)
    if result.status is not sim.StepStatus.ACCEPTED:
        raise RuntimeError(result.reason)
    state_in, state_out = state_out, state_in
```

`state_in.actuator(motor).time` 是驱动已接受的累计秒数。`state_in.time[0]` 是第一个机械世界的时间。上例第一个机械步完成后，两者分别为 0.001 和 0.0001。第十个机械步完成时两者才对齐。传感器读数保留在最近一次驱动采样时刻，安装点的 `line` 则描述最近一次传力的几何。框架不自动插值、预测、求平均或补齐时间。固定步长的外部模型和机械后端分别检查自己的步长。

## 读取、修改与重试

- 每次成功的驱动子步后，通过 `state_out.actuator(motor)` 查看候选状态。多端口读 `.ports[name].effort`。输入状态和已发布快照保持不变。
- 本轮至少成功调用一次驱动后，可读写 `control.joint_f` 和 `control.site_f`。请在最后一个驱动子步后修改载荷。继续推进任一驱动会重新生成载荷，要保存中间读数可用 `.copy()`。修改只作用于本次机械步，后续保持的是驱动的端口出力。
- 例如想用等长子步的平均关节力矩，可以在循环中保存每次的 `control.joint_f.copy()`，循环后写入 `control.joint_f[:] = sum(loads) / len(loads)`。此处 `loads` 是每次采样得到的完整关节载荷数组列表。变步长时需要根据样本代表的时间区间加权。
- 子步之间可以修改命令。最后一次驱动调用后再改命令，需要重新调用驱动。若要从已接受的历史重算，先用 `control.clear_actuation()` 放弃整轮候选。该操作保留当前命令。
- `ACCEPTED` 发布这一轮的驱动历史。收到 `REJECTED` 时从原输入重放子步和命令序列。`UNKNOWN` 要求重置求解器。`SolverHostWorlds` 仅提交成功世界的历史。
- 机械帧中的执行器记录随机械步一起提交。独立缓冲区允许自行接续、保留或舍弃电机结果。两种接口都采用同步调用。

## 各层的回退能力

一个 1 ms 通信段内让电机走十个 0.1 ms 子步，只需要连续推进。若在相同的 1 ms 区间反复试算，通信段起点必须能保留或恢复。对每个参与者查询它向调用者公开的 [`capabilities`](actuator-models.md#后端能力声明)。

| 查询对象 | 目前可以做什么 | 使用边界 |
| --- | --- | --- |
| `drive.capabilities` | 内置 Host 和 NativeTYX 支持变步长、子步、试算、放弃候选和复位。外部模型按适配器声明。 | `control.clear_actuation()` 放弃本轮所有驱动候选，保留控制命令。 |
| [`PhyCoreRuntime`](../../src/phymeo/backends/phycore_runtime.py)、`PhyCoreCpuRuntime` | `begin_execution` → `enqueue_step` → `complete_execution` 完成试算，然后用 `accept_execution` 或 `discard_execution` 选择是否提交。 | `discard_execution` 只能撤销仍在等待提交的候选。 |
| [`SolverPhyCore`](../../src/phymeo/sim/_phycore.py) | 固定步长、子步、试算、提交、丢弃与复位。 | [原生 CUDA 和 TYX](../../src/phymeo/backends/_phycore_owners.py) 可以保留一个未提交的通信区间。通过 `commit()` 或 `rollback()` 结束试算。已提交的历史帧不能直接恢复。见[联合步进](coupled-stepping.md)。 |
| `SolverMuJoCo` | 固定步长推进和复位。 | 当前公开接口的 `trial_step` 和 `rollback` 均为 `False`。 |
| `SolverArticulation`、`SolverHostWorlds` | 支持变步长和复位。默认 `SolverArticulation` 的 `host_robot` 实例还支持只读 `trial_step`。 | 明确拒步可以重试。成功步没有公开的撤销操作。 |
| [`CoupledClothSolver`](../../src/phymeo/sim/_coupled_cloth.py) | 可变步长、子步、检查点、恢复与复位。 | `solver.restore(saved)` 返回新的有效输入状态，包含执行器记忆。只接受该实例最近签发的有效检查点，恢复后该检查点失效。 |

`State.snapshot()` 用于保留读数。成功推进后，仅仅保留旧的 `state_in` 或不交换 Python 变量，不能恢复后端物理状态。收到 `UNKNOWN` 时仍需遵循求解器的恢复要求。

参见[驱动和传动](actuation.md)、[多端口外部模型](actuator-models.md)及[步进测试](../../tests/sim_v1/test_actuation_step.py)。
