# Phymeo

Phymeo 是面向机器人、刚体接触、布料和柔性体的物理仿真引擎。使用 Python 3.11 或更新版本，在仓库根目录运行 `python -m pip install -e .`。

[使用指南目录](docs/README.md) · [环境安装](docs/guides/environment-and-ci.md) · [原生渲染](rendering/docs/quickstart-zh.md) · [运行测试](tests/README.md)

刚体仿真可通过 `sim.ModelBuilder` 构建模型，由 `sim.solvers.SolverPhyCore` 负责单步或批量推进。旧接口迁移和运行时配置见 [PhyCore 运行时](docs/guides/phycore-runtime.md)。

## 用公共 Python 接口推进一步

新场景从 `phymeo.sim.ModelBuilder` 开始。用 `finalize(device=...)` 冻结模型，选择能处理该模型的求解器，再用 `solver.step(a, out, control, contacts, dt=...)` 推进。应用持有两个状态缓冲区，收到 `ACCEPTED` 后交换，读到的就是已提交状态。

需要默认地面的交互环境可用 `phymeo.SceneBuilder()`。每个世界独立获得一个位于 `z=0` 的水平碰撞面。刚体场景会复用已声明的静态上向平面，粒子场景会优先使用 `add_ground_plane(height=...)` 的高度。可用 `set_default_ground(False, world=...)` 只关闭指定世界的自动地面。已有 `ModelBuilder()` 调用保持显式建模。

在仓库根目录用 Python 3.11 或更新版本执行 `python -m pip install -e .`。以下例子使用随包的固定基座机械臂和 HOST 求解器。只驱动 `yaw`，从静止施加 2 N·m，推进 1 ms，再读取工具连杆的世界位姿。

```python
from pathlib import Path
from phymeo import sim

builder = sim.ModelBuilder(gravity=(0, 0, 0))
arm = builder.add_urdf(Path(sim.__file__).with_name("arm.urdf"), actuated_joints=("yaw",))
model = builder.finalize(device="cpu")
tool = model.lookup(arm, "link", "tool")
a, out, control = model.state(), model.state(), model.control()
control.set_joint_targets(arm, feedforward=(2.0,))

with sim.solvers.SolverArticulation(model) as solver:
    receipt = solver.step(a, out, control, None, dt=0.001)
    if receipt.status is not sim.StepStatus.ACCEPTED:
        raise RuntimeError((receipt.status, receipt.reason))
    a, out = out, a
    xyz, xyzw = sim.link_pose(model, a.snapshot(), tool)
    print(a.joint_q, a.joint_qd, xyz, xyzw)
```

在安装了对应 TYX 后端的环境里，同一 CPU 模型可以直接交给 `sim.solvers.SolverXPBD(model)` 或 `sim.solvers.SolverPhyCore(model)`。GPU 则从 `device="cuda:0"` 的模型开始。可运行的 CPU/CUDA 示例和各后端依赖见[机械臂与粒子示例](docs/guides/host-solvers.md)。新增求解器、接入执行后端和优化内核都沿用这条公共路径，具体职责、步进契约和验收标准见[公共模型与求解器接入](docs/architecture/public-solver-path.md)。

给关节挂接电机时，参阅 [Actuation 架构与调用示例](docs/guides/feat-actuation.md)。三个示例分别演示理想驱动、TYX 直流伺服和用户自定义黑盒模型。

## 专项场景与后端

颗粒和连续体可通过 `sim.solvers.create_solver("mpm_tyx", model)` 使用随包交付的 MPM-TYX 求解器。见 [CUDA 沙块案例与依赖](docs/guides/implicit-mpm-tyx.md)。

需要导入 MuJoCo 资产或读取设备数据时，可查阅[场景编译](docs/architecture/unified-scene-compilation.md)、[恢复检查点](docs/guides/mujoco-tyx-checkpoint.md)、[观测和奖励](docs/guides/mujoco-tyx-task-workspace.md)、[控制输入](docs/guides/mujoco-tyx-device-controls.md)和[设备接触](docs/guides/resident-device-contact.md)。

MuJoCo 3.8.0 模型通过 `MuJoCoTyxSolver` 在 TYX 上执行。求解内核随 Phymeo 源码和 wheel 交付。安装与步进示例见 [tyx-core-solver](docs/guides/external-mujoco-tyx.md)。

摩尔线程 GPU 的动力学入口、可运行示例见[在 MUSA 上运行双世界滑块](docs/guides/mujoco-tyx-musa-slider.md)。

### 抓取、接触与渲染示例

仿真场景的相机标定、Vulkan 离屏渲染和回放录制见[渲染快速入门](rendering/docs/quickstart-zh.md)。

在已安装本地 Phymeo 的环境中，从仓库根目录执行下列示例。第一个运行 Panda 抓起边长 50 mm、质量 100 g 的自由立方体，在持载时接受新的放置距离，然后松指。第二个用刚体和可动布面构建同一场景，记录四个物理步的接触力和深度观测。输出路径请选择新文件。

```powershell
python examples/robot_payload_pick_place.py --shape box --interactive --output panda-box.json
python examples/declared_contact_scene.py --case tool-sheet --backend host --depth --output tool-sheet.json
```

机器人从 `RobotPayloadScene.step(...)` 接受新命令；声明式场景从 `ContactSceneBuilder` 登记物体、材料对和世界。两者都可用 `reading, geometry = scene.observe_scene()` 从同一时刻取观测和几何。首次使用 TYX 设备后端请先核对本机环境。[安装与后端](docs/guides/environment-and-ci.md) · [公开场景及单位](docs/benchmarks/p65-declared-contact-scenes.md)

## 安装与验证

```sh
uv sync --locked --group dev
uv run --no-sync python tools/test.py smoke
uv run --no-sync python examples/free_fall.py
uv run --no-sync python examples/hanging_chain.py
uv run --no-sync python examples/guarded_step.py
uv run --no-sync python examples/spinning_body.py
uv run --no-sync python examples/cloth_patch.py
uv run --no-sync python examples/falling_spheres.py
uv run --no-sync python examples/learned_free_particles.py
uv run --no-sync python examples/point_impulse.py
```

安装可选 tyx/CUDA 环境后，可执行 `uv run --no-sync python examples/tyx_cloth.py --mode cuda`，与独立 FP64 参考做 30 步对照。`--mode cpu_cpp` 使用实际 C++ 编译；解释器使用 `--mode interpret`。输出包含残差、轨迹差异及含同步/传输的耗时，不把小布片示例作为 GPU 加速比基准。

使用 `--cuda-graph` 启用 CUDA 图重放。`python examples/compare_cuda_graph.py` 比较图重放和直接启动的状态、报告与单步耗时。

原生 pip 用户在激活的 Python 3.11+ 虚拟环境中执行：

```sh
python -m pip install --require-hashes -r requirements/dev.lock
python -m pip install --no-deps --no-build-isolation -e .
python tools/test.py smoke
```

构建与独立安装验证：`python -m build --no-isolation`，然后 `python scripts/verify_wheel.py`。后者先检查 wheel 的 Python 源码与当前 checkout 一致，再使用系统临时目录中新建的原生 pip 环境安装，需要读取公开包索引；它不会自动构建旧 wheel。CI 配置覆盖 Windows/Linux × Python 3.11/3.12 × uv/pip；工作流是否实际成功以 Actions 结果为准。

## 通用碰撞检测

固定基座机器人可用 `phymeo.load_urdf(path)`、`phymeo.load_mjcf(path)` 或选装 OpenUSD 后的 `phymeo.load_usd(path)` 读入。三者提供 `asset.model`、具名连杆碰撞形状和由关节坐标生成的 `asset.collision_motion(q)`。将这些形状与有限 `phymeo.Heightfield` 注册到同一 `CollisionModel`，即可在公共查询中读到工具球的双侧接触点。静止地形还支持直线移动球的首次及末次相触。[高度场用法](docs/guides/rigid-heightfield.md)

刚体检测可对两张独立闭合凹面返回真实三角边界、双方材料地址和规定平移的首触时刻。有限圆柱–球、圆锥–半空间和椭球–半空间可读取解析支撑特征。这些窄相运行在 HOST。[双网格查询](docs/guides/double-mesh.md)

`phymeo.detect` 在同一模型中查询刚体–刚体、刚体–柔体和柔体–柔体形状对。使用 `CollisionWorkspace` 可选择 HOST、tyx interpret 或 CUDA 宽相。结果分别标识过滤原因、几何见证、缺少窄相和容量不足。[碰撞查询与适用范围](docs/benchmarks/p65-collision-public-catalog.md)

结构连杆通过 `ClothLinkMaterial` 与可变形三角面交换力。有限轴段或端帽上的载荷同时作用到布的材料节点和铰接关节。铰接步使用 HOST FP64，接触力也可显式交给 `TyxNormalLayer`。离线回放可在同一作用点切换布与连杆的受力方向，力用 N 显示，背板冲量用 N·s 显示。

## 布料接触与搬运案例

在已安装本项目的 Python 环境中运行。下面的命令分别保存 0.125 s 冲击和双夹爪搬运的真实轨迹，输出文件必须是新路径。

```sh
python examples/compliant_cloth.py --case impact --output impact.json
python examples/compliant_cloth.py --case handoff --output handoff.json
python examples/compliant_cloth.py --case handoff --robot articulated --output articulated.json
python examples/export_compliant_replay.py articulated.json articulated.html
```

用浏览器打开 `articulated.html` 即可离线播放，或在[轨迹查看器](docs/demos/compliant-cloth.html)选择其他 JSON。`support` 运行持续外载对照，`no-grip` 运行夹爪摩擦为零的失败对照。回放读取已存布节点、有限夹爪贴片与施加载荷，可暂停、逐帧查看和跳到任一实际阶段。

`CompliantClothContactProgram` 是公共 NumPy 程序。配置布的距离与弯曲材料、三角面厚度、静止或机器人附着的有限贴片后，用 `program.stepper(settings)` 推进场景。载荷由三角面三个厚度点采样，材料与接触共同推动布和机器人；穿透和峰值按采样报告。这个入口适合小步长案例。边缘之间的接触、连续扫掠与折叠自接触仍有单独的覆盖要求。回放附带 Three.js r160，可离线使用。[Three.js](https://github.com/mrdoob/three.js/tree/r160) · [MIT 许可](docs/demos/vendor/three-r160.LICENSE)

`--robot articulated` 选择两台固定基座肩肘转动、平行双指移动的机械臂。默认 `cartesian` 使用两条直线轴。两者共享布、有限贴片、接触定律、积分器和按实测载荷推进的交接流程。换装自定义硬件时，可以给 `build_handoff(robot=...)` 或 `run_handoff(robot=...)` 传入 A、B 两个夹爪的映射。每个夹爪提供机器人模型、初态、两个手指连杆、工具位置测量和返回受限驱动力的控制方法。

公共 `phymeo.solve_point_ik(model, seed, link_index, local_point, target_position)` 为机器人树上指定连杆的局部点求世界坐标目标。可用 `active_joints` 只驱动选定关节。结果包含目标关节坐标、实际位置残差和停止原因。控制器把目标传给 `solve_bounded_pd`，将有限驱动力交给 `SceneStepper`，由动力学和接触决定下一状态。这里的 IK 任务只指定点位置。数值方法参考 [Modern Robotics 的数值逆运动学](https://modernrobotics.northwestern.edu/nu-gm-book-resource/6-2-numerical-inverse-kinematics-part-2-of-2/) 和 [Pinocchio 的阻尼求解示例](https://gepettoweb.laas.fr/doc/stack-of-tasks/pinocchio/master/doxygen-html/md_doc_b_examples_d_inverse_kinematics.html)。

机器人限位和碰撞由公共 `JointLimits`、`LinkCapsule`、`CollisionPlane` 和 `RobotContactSystem` 配置。它们独立于布料案例：`CompliantRobotContactProgram(system).stepper(settings)` 可直接推进多台机器人，也可把同一个 system 传给 `CompliantClothContactProgram(..., robot_contact=system)`。软限位产生弹簧及闭向阻尼力；胶囊—胶囊和胶囊—无限平面接触通过同一世界点交换力与力矩。无需改写机器人惯性模型，关节位置不会被强制截断。

```python
import numpy as np
import phymeo as ph

# model 是已有的 RobotModel；每个有限界对应一个标量关节。
bounds = ph.JointLimits(lower, upper, stiffness=2000.0, damping=8.0)
system = ph.RobotContactSystem(
    {"arm": model},
    limits={"arm": bounds},
    capsules=(ph.LinkCapsule("forearm", "arm", link_index,
                            np.zeros(3), local_tip, radius_m=0.006),),
    planes=(ph.CollisionPlane("floor", np.array([0., 0., 1.]), 0.0),),
)
program = ph.CompliantRobotContactProgram(
    system, max_penetration_m=0.01, max_joint_violation=0.02)
# SceneState/SceneInputs 使用同一 "arm" 域，交给 program.stepper(...)。
```

`solve_point_ik(..., limits=bounds)` 只约束目标坐标，实际关节受外载时可以发生并记录有限的限位压缩。同一连杆上的形状作为一个刚体；其他碰撞对默认开启，机械连接处的排除须用显式形状名称。当前是 NumPy 小步长采样响应，平面为无限半空间，不能据此声称连续防穿透或自动避障。布与夹爪仍使用有限贴片，任意布面与胶囊的碰撞尚未接入。新版 articulated 案例附带上臂、前臂和腕部六个碰撞体，回放读取同一模型的形状与载荷。设计参考 [Newton 的形状与过滤配置](https://newton-physics.github.io/newton/latest/concepts/collisions.html) 与 [MuJoCo 的限位／接触约束说明](https://mujoco.readthedocs.io/en/stable/computation.html)。

### 调整布料的柔软度

递布支持 `--fabric reference` 和 `--fabric soft`。两档总质量都是 48 g，每条边的拉伸柔量都是 0.001 m/N。软档把铰链弯曲柔量从 20 提高到 2000 (N·m)⁻¹，建议网格从 2 × 3 个节点增加到 7 × 3 个节点，给 12 cm 布幅留下可弯曲的中间列。省略参数沿用原递布材料。

```sh
python examples/compliant_cloth.py --case drape --fabric reference --output drape-reference.json
python examples/compliant_cloth.py --case drape --fabric soft --output drape-soft.json
python examples/compliant_cloth.py --case drape --fabric soft --bend-compliance 200 --output drape-mid.json
python examples/compliant_cloth.py --case handoff --robot articulated --fabric soft --initial-tilt-deg 2 --output soft-handoff.json
python examples/export_compliant_replay.py soft-handoff.json soft-handoff.html
```

`drape` 把布水平放在两条支承上。比较不同柔量时保持网格、重力和步长一致。递布命令里的 2° 控制初始放置姿态，省略时布竖直放置。若接触穿透超过上限，程序会保存停止帧，便于检查夹爪和布边的相对位置。

自定义材料可以用 `dataclasses.replace(SOFT, bend_compliance=...)` 传给 `build_handoff(fabric=...)` 或 `run_handoff(fabric=...)`。增大弯曲柔量使铰链更易弯曲，`grid=(列数, 行数)` 独立指定分辨率。数值对应离散的边与铰链。实际面料可以用相同试片和载荷做标定。[材料与网格定义](src/phymeo/experiments/sheet_fabric.py) · [Baraff 与 Witkin 的布料抗拉和抗弯模型](https://graphics.stanford.edu/courses/cs448-01-spring/papers/baraff2.pdf)

## 文档检查

需要 Python 3.11+，不需要安装第三方包。

```sh
python scripts/check_docs.py
```

## 相关项目

[TYX](https://github.com/ChenxrC/tyx) 为可选的计算与设备执行后端。各模块的上游源码、资产和第三方许可随对应模块保留。更多用法见[实验示例](experiments/README.md)和[刚柔耦合回放](docs/demos/rigid-cloth.html)。
