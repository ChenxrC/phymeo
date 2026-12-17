# 多个求解器如何交换数据

文件格式决定加载方式，物理角色决定运行入口。`phymeo.backends` 提供 `MRDF`、`FMI`、`CustomDLL` 及其适配器。`phymeo.actuation` 保留原导入路径。

| 物理职责 | 建模入口 | 时间和状态归属 |
| --- | --- | --- |
| 用测量和目标计算命令 | `actuation.ExternalController` | 控制器采样周期、控制器记忆 |
| 根据运动和命令计算力或力矩 | `actuation.ExternalModel` 与 `builder.add_actuator` | 驱动实例的时钟和状态，多个机械端口共用一次计算 |
| 独立推进一个完整的信号模型 | `sim.solvers.SolverExternal` | 外部求解器自己的时钟、输入字典和状态缓冲 |
| 处理刚柔接触和约束迭代 | 现有接触求解器与点响应接口 | 求解器步内的工作区。同一个时间步可多次查询响应 |

普通电机、液压缸仍然可以手动调用 `drive.step(...)`、编辑 `control.joint_f` 或 `control.site_f`、再调用 `solver.step(...)`。已有[驱动与机械的自动交换](coupling-design.md)仍使用 `SolverCoupled(mechanics, actuators=[drive], method=...)`。以下入口用于各自都能独立推进的系统。

## 只有一个外部物理系统

[SolverExternal](../../src/phymeo/sim/_solver_external.py) 借用一个能够从显式记忆恢复结果的 `ExternalBackend`。直接使用文件中的 Real 标量名和文件单位，向量使用导出的各个标量名。`control()` 将文件声明的输入初始化为零。没有元数据的适配器由用户填写命名输入。`initial_outputs` 仅设置起始时刻对外可读的反馈，文件内部初值仍由模型决定。

以下代码使用 SDK 的 `fullrobot_1119.mrdf`，`archive` 指向该文件。只运行可信模型，原生依赖见 [MRDF 部署](mrdf.md)。

```python
from phymeo import backends, sim

with backends.MRDF(archive, solver_method="Dassl", tolerance=1e-5) as backend:
    robot = sim.solvers.SolverExternal(backend, timestep=0.002)
    current, out = robot.state(), robot.state()
    inputs = robot.control()
    inputs["u1"] = 1.0

    receipt = robot.step(current, out, inputs)
    if receipt.status is sim.StepStatus.ACCEPTED:
        current, out = out, current
        print(current.time, current.outputs["joint1_phi"])
```

同一个模型也可使用 `sim.solvers.create_solver("external", backend, timestep=0.002)`。支持试算时，`trial_step` 返回独立候选状态或拒步回执，不改动输出缓冲。`reset()` 返回新初态，输出缓冲使用 `robot.state()` 重新分配。后端由创建它的调用方关闭，可以在一个 `with` 中供多台设备使用。

## 多个系统共用一个交换区间

[SolverCoupled.from_solvers](../../src/phymeo/sim/_solver_group.py) 借用一组具名同步求解器。每个系统使用自己的状态类型、输入类型、内部积分步长和回执。名称由调用者指定。传给组的 `dt` 是交换区间长度。固定步长必须能到达交换边界，多步区间需要相应求解器支持子步。框架在第一次推进前检查全部时间网格。

下面是同一文件的两个独立实例。用第一轴速度差演示阻尼反馈，假设两轴初速度均为零。`exchange` 为当前接收方填写命令。反馈映射和单位转换由交换算法负责。

```python
from phymeo import backends, coupling, sim

def exchange(name, states, inputs):
    left = states["left"].outputs["joint1_dphi"]
    right = states["right"].outputs["joint1_dphi"]
    torque = 0.1 * (right - left)
    inputs["u1"] = 1.0 + torque if name == "left" else -torque

with backends.MRDF(archive, solver_method="Dassl", tolerance=1e-5) as backend:
    systems = {
        name: sim.solvers.SolverExternal(
            backend, timestep=0.002, initial_outputs={"joint1_dphi": 0.0}
        )
        for name in ("left", "right")
    }
    group = sim.solvers.SolverCoupled.from_solvers(
        systems, method=coupling.Jacobi(exchange=exchange)
    )
    current = {k: s.state() for k, s in systems.items()}
    out = {k: s.state() for k, s in systems.items()}
    inputs = {k: s.control() for k, s in systems.items()}

    for _ in range(3):
        results = group.step(current, out, inputs, dt=0.004)
        if group.needs_reset or any(
            r is None or r.status is not sim.StepStatus.ACCEPTED for r in results.values()
        ):
            raise RuntimeError(results)
        current, out = out, current
```

- `Jacobi` 在任何一方推进之前，使用段初状态准备全部输入。实际计算可以顺序执行。
- `GaussSeidel` 和 `Explicit` 按注册顺序逐个交换和推进。后面的系统能看到前面已完成的段末状态。
- 每次回调只写入接收方的输入。按只读方式借用 `states` 中的对象。已分组的求解器由组推进，回调中不要再次调用其 `step`。重试时直接赋值，避免重复累加载荷。
- 也可自定义 `phases(names)` 返回有序分组，并实现 `exchange(name, states, control)`。同一组先准备输入，再依次调用物理求解器。一次显式交换中每个系统恰好出现一次。自定义方法如持有历史可以提供 `reset()`。

## 失败时保留真实进度

| 结果 | 处理 |
| --- | --- |
| 全部 `ACCEPTED` 且无需重置 | 交换两套缓冲。每份 `StepReceipt` 保留原生运行标识、世界、时钟和子步数 |
| `REJECTED` 且无需重置 | 保持缓冲顺序。已有参与方完成时，用相同状态缓冲和相同 `dt` 重试。已接受的参与方不会重复推进。尚未调用的参与方返回 `None` |
| `PARTIAL`、`UNKNOWN`、要求重置或执行中抛出异常 | 暂停交换。查看 `group.last_receipts` 与 `group.needs_reset`。异常时缺少回执不能证明未推进。全部支持重置时用 `group.reset()` 取得新输入帧，重新分配输出缓冲。否则重新创建所需的求解器与组 |

这里保留每个参与方实际提交的结果，未提供跨任意引擎的原子提交。`FixedPoint` 目前只适用于具备试算能力的驱动与机械绑定。任意异步设备提交、强耦合收敛判据、不可重放外部引擎的撤销，都需要对应的执行契约。

## 可运行验证

- [关节与粒子双向交换、分组重试和时钟校验](../../tests/sim_v1/test_solver_group.py) 同时覆盖 `sim.State/Control` 和 `ParticleState/StepInputs`。使用 `--tyx-mode=cpu_llvm` 或 `--tyx-mode=cuda` 运行真实粒子求解器。
- [MRDF 运行历史与资源隔离](../../tests/sim_v1/test_mrdf.py) 覆盖两个世界、同一冻结模型的两次独立运行、局部释放和拒步重试。
- [原生 MRDF 多实例](../../tests/sim_v1/test_mrdf_native.py) 和 [OpenModelica FMU](../../tests/sim_v1/test_multiport_actuation.py) 验证同一类后端可分别担任独立系统或设备模型。
