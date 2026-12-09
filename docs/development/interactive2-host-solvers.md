# 用冻结场景运行机械臂

安装 Phymeo 后，从任意目录运行以下命令。随包附带的两关节机械臂与 PR00 对照资产具有相同的 SHA-256。

```console
python -m phymeo.sim.arm_host --adapter host_robot --case weak
python -m phymeo.sim.arm_host --adapter host_batch --case limit
```

弱前馈应接受 1000 步。强前馈应在第 593 次尝试返回拒步，最后确认的物理时间为 0.592 秒。两种适配器均复用现有 HOST 动力学。

| 使用方式 | 建模入口 | 运行时控制与读回 |
| --- | --- | --- |
| 原直接 HOST | `ContactSceneBuilder.add_urdf(...)`，再 `build(backend="host")` | 按刚体编号提供 `RobotCommand`，读取场景观测 |
| 原编译 HOST | `ArticulationWorld` → `SceneDeclaration` → `compile_scene` | 按世界键调用 `set_controls`，读取 `snapshot` |
| 统一接口 | `ModelBuilder.add_urdf`、`set_initial_state`、`set_drive`、`finalize` | 用登记句柄设置关节目标，选择 `host_robot` 或 `host_batch` |

```python
from phymeo import sim

builder = sim.ModelBuilder(world_key=17)
arm = builder.add_urdf(path, name="arm")
builder.set_drive(arm, kp=10, kd=1, effort_limit=[12, 8])
model = builder.finalize()
a, out, u = model.state(), model.state(), model.control()
u.set_joint_targets(arm, q=[0, 0], feedforward=[0.1, 0.2])
with sim.solvers.SolverArticulation(model, adapter="host_robot") as solver:
    receipt = solver.step(a, out, u, dt=0.001)
    if all(receipt.accepted):
        a, out = out, a
        frame = solver.observe()
        print(frame.time, frame.joint_q, frame.drive_effort)
    elif any(receipt.reset_required):
        a, out = solver.reset(), model.state()
```

执行资格为单世界、一个可表示的固定基座关节树、CPU/FP64、无接触求解。驱动可按关节名选子集。构建器可放置两台机械臂并分别用 `model.lookup(handle, "collider", "tool/marker")` 定位形状。双臂同世界相互作用需要能承担双方响应的另一种后端。

每次接受只推进一次。确认拒步时，入步状态继续有效。下层可能已经推进而读回失败时，回执为 `UNKNOWN`，保留最后的完整观测，需重置后用新代次的状态继续。世界键与机器人刚体编号分别映射；示例的世界 17 与内部刚体 1 可以区分。旧编译批在中间世界失败时，三个帧号实测为 `[11, 10, 10]`，须整批重置。

### 公共步进接口

`sim.solvers.SolverArticulation` 支持上面的显式输出缓冲区写法，也支持
`result = solver.step(state, control, dt=dt)`。两种调用共用同一个状态发布过程。
显式传入 `out` 时返回 `StepReceipt`，成功后可以交换缓冲区。省略 `out` 时返回
`sim.StepResult`，成功后从 `result.state` 取下一状态。确认拒步时它为 `None`，
调用方可用原输入重试。结果为 `PARTIAL` 或 `UNKNOWN` 时须先恢复运行时。

`sim.solvers.SolverXPBD` 接受 `ModelBuilder.finalize()` 得到的 FP32 粒子模型，
执行相同的 `sim.Solver` 协议。下面的例子使用同一对粒子和同一条距离约束，
在一次拒步后从原状态缩短步长重试，并打印接受后的粒子高度。

```bash
python examples/newton_style/solver_step.py --particle-device cpu
python examples/newton_style/solver_step.py --particle-device cuda:0
```
