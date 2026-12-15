# phymeo

面向机器人、刚体接触、布料与柔性体的物理仿真引擎设计与首版开发。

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

在安装了对应 TYX 后端的环境里，同一 CPU 模型可以直接交给 `sim.solvers.SolverXPBD(model)` 或 `sim.solvers.SolverPhyCore(model)`。GPU 则从 `device="cuda:0"` 的模型开始。可运行的 CPU/CUDA 示例和各后端依赖见[机械臂与粒子示例](docs/development/interactive2-host-solvers.md)。新增求解器、接入执行后端和优化内核都沿用这条公共路径，具体职责、步进契约和验收标准见[公共模型与求解器接入](docs/architecture/public-solver-path.md)。

给关节挂接电机时，参阅 [Actuation 架构与调用示例](docs/development/feat-actuation.md)。三个示例分别演示理想驱动、TYX 直流伺服和用户自定义黑盒模型。

## 专项场景与后端

颗粒和连续体可通过 `sim.solvers.create_solver("mpm_tyx", model)` 使用随包交付的 MPM-TYX 求解器。见 [CUDA 沙块案例与依赖](docs/development/implicit-mpm-tyx.md)。

2026 年 11 月的能力盘点见[2026-11-11功能全景](docs/development/phymeo-newton-panorama-2026-11-11.md)和[已实现连接图](docs/architecture/phymeo-newton-parity-2026-11-11.html)。专项接口文档包括[统一场景/CPU MuJoCo编译](docs/architecture/unified-scene-compilation.md)、[物理中途恢复](docs/development/mujoco-tyx-checkpoint.md)、[设备观测/奖励](docs/development/mujoco-tyx-task-workspace.md)、[设备控制输入](docs/development/mujoco-tyx-device-controls.md)、[resident设备接触](docs/development/resident-device-contact.md)。各页明确区分已验范围、待验组合与安装包状态。

MuJoCo 3.8.0 模型通过 `MuJoCoTyxSolver` 在 TYX 上执行。求解内核随 Phymeo 源码和 wheel 交付。安装与步进示例见 [tyx-core-solver](docs/development/external-mujoco-tyx.md)。

摩尔线程 GPU 的动力学入口、可运行示例和 S4000 逐步对照结果见[在 MUSA 上运行双世界滑块](docs/development/mujoco-tyx-musa-slider.md)。

### 抓取、接触与渲染示例

仿真场景的相机标定、Vulkan 离屏渲染和回放录制见[渲染快速入门](rendering/docs/quickstart-zh.md)。

P2PE 实验分支的公共承接职责与多求解器边界见
[外部接口层集成约束](docs/architecture/engine-integration.md)。该文档不赋予新运行资格。

在已安装本地 Phymeo 的环境中，从仓库根目录执行下列示例。第一个运行 Panda 抓起边长 50 mm、质量 100 g 的自由立方体，在持载时接受新的放置距离，然后松指。第二个用刚体和可动布面构建同一场景，记录四个物理步的接触力和深度观测。输出路径请选择新文件。

```powershell
python examples/robot_payload_pick_place.py --shape box --interactive --output panda-box.json
python examples/declared_contact_scene.py --case tool-sheet --backend host --depth --output tool-sheet.json
```

机器人从 `RobotPayloadScene.step(...)` 接受新命令；声明式场景从 `ContactSceneBuilder` 登记物体、材料对和世界。两者都可用 `reading, geometry = scene.observe_scene()` 从同一时刻取观测和几何。首次使用 TYX 设备后端请先核对本机环境。[安装与后端](docs/development/environment-and-ci.md) · [公开场景及单位](docs/benchmarks/p65-declared-contact-scenes.md) · [Newton 功能对照与当前边界](docs/development/phymeo-newton-20261105-coverage.md)

**定位：** phymeo 拥有物理模型、状态、碰撞、数学/学习求解器和耦合调度；[tyx](https://github.com/ChenxrC/tyx) 拥有通用计算、编译、数组、自动微分和设备执行。

> 当前处于设计与基础实现阶段。图中描述的是目标架构，不能据此推断全部模块已实现、GPU 已通过验证或整体可微。实际交付以[进度记录](docs/progress.md)为准。

上一轮基础开发已收口：交付分支 `codex/architecture-v0` 完成计划 Task 1–15。Task 16 的原始 tyx 刚体原型可在[原型 PR #1](https://github.com/ChenxrC/phymeo/pull/1) 中查阅；本分支已选择性修复并验证刚体预测，整分支独立审阅及问题修复已完成。

刚柔场景目标已完成验收：**一个可重复验证的刚柔双向交互场景**。`codex/rigid-cloth-coupling` 分支提供布片与动态球接触、联合回滚、双向/单向对照、离线回放及实际 tyx CUDA 路径。见[场景与验收设计](docs/superpowers/specs/2026-10-27-rigid-cloth-coupling-design.md)、[七个里程碑](docs/superpowers/plans/2026-10-27-rigid-cloth-coupling.md)与[逐项验收证据](docs/benchmarks/rigid-cloth-acceptance.md)。这只表示所述固定场景完成，不代表整个目标架构已实现。

P1/P2 已在 `codex/p1-p2-runtime` 完成：类型/历史合同、世界点端口、统一阶段运行器和 NumPy/tyx 刚柔迁移通过验收。修复后实际 CUDA 全回归 831 项；CPU/CUDA 各 240 帧、960 个审计子步，22 个数组分别与旧同后端参考完全一致。见[逐项验收与后续](docs/benchmarks/p1-p2-acceptance.md)、[完整实验](docs/benchmarks/p1-p2-runtime.md)和[接入合同](docs/development/runtime-contracts.md)。

P3–P5 已实现固定基座关节树、受限 StVK 四面体材料及机器人—布料—软体 CPU 双向组合。五组完整场景与重复的287个数组完全一致；S4布料/软体分别发生235/207个接触子步，见[真实回放](docs/demos/articulated.html)与[物理报告](docs/benchmarks/p5-coupling.md)。审阅修复后实际CUDA回归1138项通过，两个独立CPU环境各1014项通过；最终性能观测和工程验收见[逐项验收](docs/benchmarks/p3-p5-acceptance.md)。

P6 已接通新机器人、布料、体积材料与联合接触的真实 tyx 路径：状态容器保留 FP64，设备算术明确为 FP32；完整S2/S3/S4 CUDA与FP64对照、186数组精确重复、工程套件、独立审阅修复及180步正式串行性能均通过，证据检查点CI成功。见[P6 验收记录](docs/benchmarks/p6-acceptance.md)与[运行说明](docs/development/p6-device-chain.md)。P6最终汇总提交核验后继续 P6.5 双臂递布，现有球接触案例不能证明夹爪、摩擦或复杂联合碰撞已支持。

独立整分支审阅发现的一个速度重建问题已修复。最终版本六组 CPU 与三组设备实验共 **9,600 个子步全部通过**；CPU 和 CUDA 各两次 240 帧的 22 个数值数组均逐元素一致。CUDA 与同顺序参考的球/布最大位置差为 **0.111/0.020 mm**，低于 2 mm 门槛。[离线回放](docs/demos/rigid-cloth.html)与[完整报告](docs/benchmarks/rigid-cloth.md)均来自修复版；半步长实验仍显示约 0.145 m 的球轨迹差，保留时间步敏感性限制。

![phymeo 架构图](docs/architecture/phymeo.png)

## 设计与实施入口

| 内容 | 入口 |
| --- | --- |
| 公共 Python 路径、求解器职责、提交与重试、开发验收 | [公共模型与求解器接入](docs/architecture/public-solver-path.md) |
| 机器人＋布料＋最小体积软体及后续设备链路的范围与里程碑 | [集成框架行动大纲](docs/superpowers/plans/2026-10-27-integrated-framework-outline.md) |
| P6 后新增：A 夹起软布→交给 B→平台放置，Three.js 三维回放 | [P6.5 综合案例目标](docs/superpowers/plans/2026-10-27-dual-arm-cloth-handoff-milestone.md) |
| 新机器人/软体核心真实 tyx 执行、明确 FP32 门槛 | [P6 设计](docs/superpowers/specs/2026-10-28-p6-tyx-chain-design.md)与[实施计划](docs/superpowers/plans/2026-10-28-p6-tyx-chain.md) |
| P1/P2 已实现的类型、阶段、事务和扩展规则 | [运行器合同与示例](docs/development/runtime-contracts.md) |
| P1/P2 完成度、迁移证据与下一阶段交接 | [逐项验收](docs/benchmarks/p1-p2-acceptance.md) |
| 可复现的 tyx 性能/能力问题与 agent 交接 | [tyx_flaw](tyx_flaw/README.md) |
| 可延期问题、原因、代码定位与 agent 交接 | [遗留问题](docs/legacy-issues/README.md) |
| 每阶段性能记录协议与待剖析热点 | [性能瓶颈台账](docs/performance-bottlenecks/README.md) |
| 离线 HTML 架构图 | [下载/打开 phymeo.html](docs/architecture/phymeo.html) |
| 可编辑矢量图 | [phymeo.svg](docs/architecture/phymeo.svg) |
| 物理模型、接口与算法边界 | [架构说明](docs/architecture/overview.md) |
| 两人并行分工、里程碑与测试建议 | [开发与测试](docs/development/team-and-tests.md) |
| uv/pip、私有依赖、CPU/GPU CI 与发布计划 | [环境与 CI](docs/development/environment-and-ci.md) |
| 首版可执行大纲 | [v0 实施计划](docs/superpowers/plans/2026-10-27-v0-foundation.md) |
| 已验证结果与下一步 | [进度记录](docs/progress.md) |
| 刚柔固定场景、数值轨迹与对照命令 | [复现实验](docs/benchmarks/rigid-cloth.md) |
| 双向/单向真实轨迹的暂停与逐帧对比 | [离线回放](docs/demos/rigid-cloth.html) |

GitHub 文件页不直接运行 HTML；下载后用浏览器打开即可，无网络字体或脚本依赖。

## 当前基础包与验证

已提供粒子数据合同、NumPy 半隐式 Euler、XPBD 距离/平面约束，以及布片结构/剪切网格与面积质量构建器。刚体支持自由平移/旋转、四元数与陀螺项，并新增球形边界对静态平面的无摩擦、零恢复接触。粒子与刚体均可通过共用 Stepper 验收候选并做一次同物理问题回退，刚体快照包含姿态、角速度与力矩。

`ParticleRigidPorts` 提供同作用点的粒子／刚体冲量交换、角冲量记账及每端口有效逆质量，两组状态数值失败时同时回滚。它是耦合响应算子，尚不负责求接触或约束冲量。

P6.5新增`WeightedPointPort`和`PointPairOperator`：面/边重心作用点保留共享节点/关节交叉响应，同域正负载荷合并后只产生一个候选。新增点/三角、边/边静态最近点查询，返回可组合的凸权重；主机FP64映射/几何与底层实际tyx模式明确分开。它们尚未构成双臂接触求解器；近平行边等明确拒绝条件见[几何合同](docs/superpowers/specs/2026-10-28-p65-feature-geometry-design.md)，不得捕获异常后跳过接触对。[小负载性能](docs/performance-bottlenecks/measurements/p65-foundation.md)只作集成观测。

`solve_friction_disk`提供给定法向冲量、固定切向基、正定2×2有效响应下的局部黏着/动摩擦解，含KKT和能量拒绝门禁；它尚未接入完整多接触与时间积分程序。合同及跨精度边界见[H2a规格](docs/superpowers/specs/2026-10-28-p65-friction-disk-design.md)。

`MultiDomainPointOperator`把A/B/布等域的全部点载荷合并后，每域只求一次候选，全部验证成功才返回。两个实际tyx机器人＋布域的三模式共享响应已测试；图不自行判定接触成立，也不代替全场景时间事务，见[H1c合同](docs/superpowers/specs/2026-10-28-p65-domain-point-graph-design.md)。

`solve_contact_impulses`联合求已共点、固定构型、零恢复系数下的法向与库仑切向冲量，最终使用实际端口响应复核互补、摩擦和能量，再从原快照施加一次总冲量。两实际tyx机器人＋节点的高/低摩擦小例已在三模式通过；它尚未推进时间或实现布面碰撞、持续夹持，见[H2b范围](docs/superpowers/specs/2026-10-28-p65-contact-impulse-design.md)。

`solve_bounded_pd`在同快照M/b上求有界隐式自由预测effort，保留关节质量耦合和真正的饱和解。输出effort送给实际动力学；返回的预测值仅作控制证据，不写回状态。它尚不包含目标限速/阶段历史、关节限位或接触后的闭环稳定性承诺，见[H3a合同](docs/superpowers/specs/2026-10-28-p65-bounded-control-design.md)。

NumPy 支持 FP32/FP64；可选 tyx 已实现 FP32 粒子/自由刚体积分和着色 XPBD 距离/平面投影。`TyxRigidSemiImplicitSolver` 验证了 interpret、实际 C++ 和 CUDA 的平移、四元数、陀螺项与异常回滚。`TyxCoupledXPBDSolver` 已执行真实设备刚柔接触并通过完整 240 帧对照与独立重复。独立的粒子 `TyxXPBDSolver` 可选择图重放一轮投影；联合驱动暂未采用 CUDA 图，均保留主机残差检查。安装及已验证模式见[环境说明](docs/development/environment-and-ci.md)。

学习型 provider 必须配置独立物理验收器。目前 `FreeParticleVerifier` 验证自由粒子的离散运动方程；附有两系数数据回归、留出验证和错误候选回退示例。机器人已支持固定基座单自由度旋转/移动关节树、完整共享祖先响应与离散节点/球接触。本分支也有使用距离、弯曲和摩擦的 NumPy 布料搬运入口，见下方的布料接触案例。浮动基座、闭环和任意形状的连续碰撞仍超出这些案例的范围。[进度记录](docs/progress.md)

```sh
uv sync --locked --group dev
uv run --no-sync python -m pytest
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

加 `--cuda-graph` 可启用显式 CUDA 图路径。`python examples/compare_cuda_graph.py` 在相同精度、阈值和迭代规则下逐步核对图/直接启动的状态及报告，并计量完整 step；本机小场景结果见[进度记录](docs/progress.md)，不代表其他场景或机器的加速比。

原生 pip 用户在激活的 Python 3.11+ 虚拟环境中执行：

```sh
python -m pip install --require-hashes -r requirements/dev.lock
python -m pip install --no-deps --no-build-isolation -e .
python -m pytest
```

构建与独立安装验证：`python -m build --no-isolation`，然后 `python scripts/verify_wheel.py`。后者先检查 wheel 的 Python 源码与当前 checkout 一致，再使用系统临时目录中新建的原生 pip 环境安装，需要读取公开包索引；它不会自动构建旧 wheel。CI 配置覆盖 Windows/Linux × Python 3.11/3.12 × uv/pip；工作流是否实际成功以 Actions 结果为准。

## 通用碰撞检测

固定基座机器人可用 `phymeo.load_urdf(path)`、`phymeo.load_mjcf(path)` 或选装 OpenUSD 后的 `phymeo.load_usd(path)` 读入。三者提供 `asset.model`、具名连杆碰撞形状和由关节坐标生成的 `asset.collision_motion(q)`。将这些形状与有限 `phymeo.Heightfield` 注册到同一 `CollisionModel`，即可在公共查询中读到工具球的双侧接触点。静止地形还支持直线移动球的首次及末次相触。[支持的文件范围与跨模块示例](docs/benchmarks/p65-robot-terrain-20261103.md) · [高度场用法](docs/development/p65-rigid-heightfield.md)

刚体检测可对两张独立闭合凹面返回真实三角边界、双方材料地址和规定平移的首触时刻。有限圆柱–球、圆锥–半空间和椭球–半空间可读取解析支撑特征。这些窄相运行在 HOST。[几何范围与实测](docs/benchmarks/p65-independent-rigid-usd-20261103.md) · [双网格读数](docs/development/p65-double-mesh.md)

[15 个碰撞案例族、74 个构型的三端验收总表](docs/benchmarks/p65-collision-public-catalog.md) · [SAP/BVH 与六组成本实测](docs/benchmarks/p65-collision-m3-spatial.md) · [旋转胶囊与变形布面](docs/benchmarks/p65-collision-m3-curved-faces.md)

`phymeo.detect` 在同一模型中查询刚体–刚体、刚体–柔体和柔体–柔体形状对。使用 `CollisionWorkspace` 可选择 HOST、tyx interpret 或 CUDA 宽相。结果分别标识过滤原因、几何见证、缺少窄相和容量不足。[宽相用法](docs/benchmarks/p65-collision-m1.md) · [球、胶囊和移动半空间的首触](docs/benchmarks/p65-collision-m2-round.md) · [凸刚体与凹闭合网格](docs/benchmarks/p65-collision-m2-closed-mesh.md) · [旋转胶囊与球的首触](docs/benchmarks/p65-collision-m2-rotating-round.md) · [凸刚体接触区域与连续区间](docs/benchmarks/p65-collision-m2-convex-hulls.md) · [凸刚体与变形布面](docs/benchmarks/p65-collision-m2-hull-surfaces.md) · [有限圆边板与布点、布面](docs/benchmarks/p65-collision-m2-rounded-plates.md) · [球与变形三角面的首触](docs/benchmarks/p65-collision-m2-sphere-face.md) · [胶囊整轴与有限布面](docs/benchmarks/p65-collision-m2-capsule-face.md) · [异体布面首触](docs/benchmarks/p65-collision-m2-triangle-pairs.md) · [同体布面自碰撞与合法邻接](docs/benchmarks/p65-collision-m2-cloth-adjacency.md) · [刚球和布面与四面体外表面](docs/benchmarks/p65-collision-m2-tetrahedral-surfaces.md) · [闭体包含、交体积与外边界首触](docs/benchmarks/p65-collision-m2-closed-volumes.md)

单爪实验可通过 `examples/compliant_cloth.py --case single-grip --output single-grip.json.gz` 运行。夹爪实际抬起 48 g 软布，零摩擦对照滑落。[实测、命令与离线回放](docs/benchmarks/p65-single-gripper-bend.md)

三类配对的法向载荷现可驱动真实刚体和布粒子。箱堆、球撞布和两片布再碰撞的完整轨迹已有 HOST、tyx interpret 和 CUDA 对照。[用法、力和运动实测](docs/benchmarks/p65-collision-m4-loads.md)

结构连杆通过 `ClothLinkMaterial` 与可变形三角面交换力。有限轴段或端帽上的载荷同时作用到布的材料节点和铰接关节。铰接步使用 HOST FP64，接触力也可显式交给 `TyxNormalLayer`。离线回放可在同一作用点切换布与连杆的受力方向，力用 N 显示，背板冲量用 N·s 显示。[接口、物理对照和回放](docs/benchmarks/p65-cloth-link-response.md)

软布双臂实验可用 `--robot articulated-palm --receiver-control cooperative` 选择带掌部和两根移动指杆的装配。交接分别检查 A 单独抬升、两爪共同承载、B 接管搬运和最终桌面支撑。每种初态的实际到达阶段均单独记录。[夹取与放台验收](docs/benchmarks/p65-soft-handoff-acquisition.md)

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

`solve_point_ik(..., limits=bounds)` 只约束目标坐标，实际关节受外载时可以发生并记录有限的限位压缩。同一连杆上的形状作为一个刚体；其他碰撞对默认开启，机械连接处的排除须用显式形状名称。当前是 NumPy 小步长采样响应，平面为无限半空间，不能据此声称连续防穿透或自动避障。布与夹爪仍使用有限贴片，任意布面与胶囊的碰撞尚未接入。新版 articulated 案例附带上臂、前臂和腕部六个碰撞体，回放读取同一模型的形状与载荷。设计参考 [Newton 的形状与过滤配置](https://newton-physics.github.io/newton/latest/concepts/collisions.html) 与 [MuJoCo 的限位／接触约束说明](https://mujoco.readthedocs.io/en/stable/computation.html)。[本节点计划](docs/superpowers/plans/2026-11-02-robot-limits-contact.md) · [带碰撞体的交接实测](docs/benchmarks/p65-robot-contact-results.json)

### 调整布料的柔软度

递布支持 `--fabric reference` 和 `--fabric soft`。两档总质量都是 48 g，每条边的拉伸柔量都是 0.001 m/N。软档把铰链弯曲柔量从 20 提高到 2000 (N·m)⁻¹，建议网格从 2 × 3 个节点增加到 7 × 3 个节点，给 12 cm 布幅留下可弯曲的中间列。省略参数沿用原递布材料。

```sh
python examples/compliant_cloth.py --case drape --fabric reference --output drape-reference.json
python examples/compliant_cloth.py --case drape --fabric soft --output drape-soft.json
python examples/compliant_cloth.py --case drape --fabric soft --bend-compliance 200 --output drape-mid.json
python examples/compliant_cloth.py --case handoff --robot articulated --fabric soft --initial-tilt-deg 2 --output soft-handoff.json
python examples/export_compliant_replay.py soft-handoff.json soft-handoff.html
```

`drape` 把布水平架在两条有限宽支承上。三组对照都用同一张 7 × 3 网格、同一步长与重力。80 ms 时，材料中心相对支承处材料列的下垂量依次为 0.72 mm（柔量 20）、8.22 mm（200）和 18.49 mm（2000）。软布在 0.12 s 内的最大边长变化低于 0.53%。递布命令里的 2° 单独控制初始放置姿态，省略时布竖直放置。使用原单面指垫和 2° 初态时，A 成功夹持后在 0.36 s 之后的抬升试算停止。布角从侧面进入指垫投影时，背侧 20.96 mm 的距离触发了穿透上限。这条命令保存真实停止帧。竖直初态跑到了 B 独立持布，在 1.39 s 时触发 B 右指垫的同类边缘问题。[各次实测及回放位置](docs/benchmarks/p65-soft-fabric-results.json)

自定义材料可以用 `dataclasses.replace(SOFT, bend_compliance=...)` 传给 `build_handoff(fabric=...)` 或 `run_handoff(fabric=...)`。增大弯曲柔量使铰链更易弯曲，`grid=(列数, 行数)` 独立指定分辨率。数值对应离散的边与铰链。实际面料可以用相同试片和载荷做标定。[材料与网格定义](src/phymeo/experiments/sheet_fabric.py) · [Baraff 与 Witkin 的布料抗拉和抗弯模型](https://graphics.stanford.edu/courses/cs448-01-spring/papers/baraff2.pdf)

## 文档检查

需要 Python 3.11+，不需要安装第三方包。

```sh
python scripts/check_docs.py
```

uv 与 pip/venv 的隔离环境、可选 tyx 安装和后续 GPU 计划见[环境说明](docs/development/environment-and-ci.md)。

## 来源与实现原则

借鉴 Newton 的公开架构与算法论文，独立定义物理数据、接口与实现，不复制其求解器源码。对照来源和 tyx 固定提交见[架构说明](docs/architecture/overview.md)。图表样式基于 Cocoon AI 的 MIT 模板改编，保留[许可声明](docs/architecture/template-LICENSE.txt)；该声明仅覆盖模板，不为整个项目指定许可证。

Transport 原交付与当前接入分支的复用范围、实际原生验证及尚未承接边界见 [Transport 复用记录](docs/transport-reuse.md)。
