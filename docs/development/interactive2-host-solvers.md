# 公共求解器的机械臂与粒子示例

从 [README 最小示例](../../README.md) 可直接运行一个 1 ms 的机械臂步进。求解器实现者请参阅[公共模型与求解器接入](../architecture/public-solver-path.md)。

## 复现原版 HOST 机械臂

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

## 用同一个循环运行不同求解器

`sim.Solver` 的同步协议是 `solver.step(a, out, control, contacts=None, *, dt) -> StepReceipt`。
`a` 和 `out` 由调用方通过同一个模型创建。确认全部接受后交换两个缓冲区。
确认拒步时保留原输入，可以调整命令或步长重试。`PARTIAL` 和 `UNKNOWN`
按回执恢复后再推进。以下三个绑定使用这个协议。

| 求解器 | 从冻结模型到步进 |
| --- | --- |
| `sim.solvers.SolverArticulation` | FP64 机械臂 → HOST → 发布到 `out` |
| `sim.solvers.SolverXPBD` | FP32 粒子 → TYX CPU LLVM 或 CUDA；固定基座标量关节树 → FP64 TYX CPU LLVM 或 CUDA |
| `sim.solvers.SolverPhyCore` | 公共 URDF、MJCF、USD 多体模型 → PHYMEO 多体模型编译器 → 原生 PhyCore CUDA 或 `mujoco_tyx` CPU/CUDA → 发布到 `out` |

粒子 XPBD 的接触冲量在 `receipt.diagnostics["contacts"]` 中。PhyCore 用编译时的固定步长，
可通过 `observe_joint_effort(out, joint)` 读取已接受的关节采样。
当前 PhyCore CPU 使用 `mujoco_tyx`，`device="cuda:0"` 默认使用原生 CUDA，
传入 `use_mujoco_tyx=True` 可在同一 GPU 模型上切换。原生执行需要匹配硬件的
codedev 载荷，通过 `PHYMEO_PHYCORE_SOURCES` 指定清单，schema 4 清单校验并加载随包 Host。
两条 CUDA 路径都支持同构多世界。用目标 builder 的 `add_ground_plane()` 设置共享地面，再用 `replicate(template, copy_count=1024)` 复制模板并 finalize 一次。单个世界可以独立施力和 reset。各格式的关节、执行器和几何支持范围见[兼容性矩阵](../architecture/multibody-compatibility.md)。

```bash
python examples/newton_style/solver_step.py --joint-device cpu
python examples/newton_style/solver_step.py --joint-device cuda:0
python examples/newton_style/solver_step.py --particle-device cpu
python examples/newton_style/solver_step.py --particle-device cuda:0
python examples/newton_style/solver_step.py --phycore cpu
python examples/newton_style/solver_step.py --phycore cuda
python examples/newton_style/solver_step.py --phycore tyx-cuda
```

### 同一台机械臂的三求解器验收

`tests/sim_v1/test_shared_joint_xpbd.py` 只调用一次 `finalize(device="cpu")`。
`SolverArticulation`、`SolverPhyCore`（mujoco_tyx CPU LLVM）和 `SolverXPBD`
分别绑定同一个模型对象。三者从静止开始，读同一个只驱动 yaw 的控制对象。
在零重力下施加 2 N·m，推进 1 ms，交换缓冲区后读取两个关节和 tool 连杆的世界位姿。
测试以 URDF 质量、惯量、质心和关节轴独立计算期望值，位姿采样使用已提交的关节位置。

关节 XPBD 在 CPU LLVM 和 CUDA 上均支持单世界、单棵固定基座且带有限上下界的转动/移动关节树。
它以关节坐标表示运动，在主机组装广义质量矩阵和偏置力，由 TYX 预测位移并按关节顺序投影限位。
每次投影都通过广义逆质量矩阵修正整棵树。每步重置限位乘子。
`joint_limit_compliance` 默认为零（硬限位），正值的单位为转动关节 rad/(N·m)
或移动关节 m/N。柔顺限位使用 compliance / dt²。关节路径当前只处理关节限位。CPU 和 GPU 使用同一组 FP64 内核；
切换时只需把 `builder.finalize(device="cpu")` 改为 `builder.finalize(device="cuda:0")`。
CUDA 路径在一次步进内保留设备工作数组，每轮投影后读回位移和乘子，由主机判断收敛。
两端均在主机组装并求逆广义质量矩阵，通过已接受状态的关节坐标计算工具世界位姿。

### CUDA 跨求解器验收

两项测试分别对同一台机械臂执行一次 `finalize(device="cuda:0")`。每项测试里的求解器共用该模型和 yaw 的 2 N·m 控制输入，各自从静止推进 1 ms。关节位置、速度和工具世界位姿使用与 CPU 三方验收相同的解析参考值和绝对容差。

有 TYX 和 CUDA 的开发机可运行以下命令。双方用例会清除本进程的载荷配置，实跑 XPBD CUDA 和 `mujoco_tyx` CUDA。只在三方用例中加载原生 PhyCore。未设置 `PHYMEO_PHYCORE_SOURCES` 时该用例会跳过；设置了无效的载荷时会失败。

```console
python -m pytest -q -rs tests/sim_v1/test_shared_joint_xpbd.py -k cuda_yaw
```

原生集成机运行同一组测试，增加 `--require-phycore-cuda`。清单缺失、TYX 不可用、没有 CUDA 设备或载荷加载失败都会使验收以非零状态退出。
手动工作流 `.github/workflows/phycore-cuda.yml` 在受保护默认分支的指定提交上执行，runner 标签为 `phymeo-gpu`。
runner 的 Python 环境需提供 pytest、NumPy 和 TYX，并通过环境变量 `PHYMEO_PHYCORE_SOURCES` 指向与设备和 Python 匹配的 codedev 载荷清单。
