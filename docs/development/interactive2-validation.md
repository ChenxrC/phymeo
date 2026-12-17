# 场景构建分支的迁移与实测

应用通过 `from phymeo import sim` 建模。先登记资产、实例、驱动和接触对，再用 `finalize()` 冻结模型。场景的参与者和接触定律决定可选后端。训练、传感和查看器应读取求解器的已提交帧，以世界键、代次和帧号关联观测。

新建应用和求解器请先读[当前公共模型与步进契约](../architecture/public-solver-path.md)。下文的 `SolverMuJoCo` 是使用 MuJoCo 编译模型的独立绑定；`SolverPhyCore` 下的 `mujoco_tyx` 路径使用 PHYMEO 多体模型编译器。[现行机械臂与粒子示例](interactive2-host-solvers.md)

12 月 8 日新增[本轮实施结果与可复现数据](../archive/reports/interactive2-overnight-20261208.md)，逐项状态在[场景构建 Excel 台账](interactive2-implementation-tracker.xlsx)。

## 在 HOST 和 MuJoCo-TYX 上运行同一份带驱动场景

随包示例读取一次两关节机械臂的 URDF，设置初始位置、速度、PD 增益和力矩上限，然后调用一次 `finalize()`。两个求解器共用该模型与同一个控制对象，各自持有物理状态和两个步进缓冲。要在已安装 Phymeo、MuJoCo 3.3.7 和项目对应 TYX 依赖的环境运行，可从源码目录外执行：

```console
python -I -m phymeo.sim.driven_arm_compare --mode cuda
```

`--mode interpret` 选择 TYX 解释执行。输出列出真实后端、世界、关节名、完成步数、两条轨迹末帧位置，以及各步位置、速度和驱动力差值的最大绝对值。[完整示例](../../src/phymeo/sim/driven_arm_compare.py)

这条绑定适用于一个世界内的固定基座普通机器人，使用标量旋转或移动关节、有限关节位置区间，且不参与接触。MuJoCo 在 CPU 编译冻结模型；控制侧按名称映射驱动并求解有界 PD 加前馈，TYX 用 FP32 推进动力学。初始坐标和速度须能精确表示为 FP32。公开时间按请求步长累加，原生有效步长和时钟可从 `solver.diagnostics` 获取。原生 XML 自带执行器或接触律的用法仍见 [DeviceMuJoCo](sim-device-contact-native.md)。

从 `632baade` 构建的 wheel（SHA-256 `4ab61469ebe4e880057d6b48d56dd8ab639a9e02f1187647f120a3b8e9f2bd85`）在源码目录外完成上例。HOST 与 CUDA 各提交八步，到 0.015625 s。随时间和关节取最大绝对差，位置、速度、驱动力分别为 2.71×10⁻⁸、7.64×10⁻⁹、2.23×10⁻⁷ 以内，各关节按转动或移动使用相应 SI 单位。专项完整解释组 29 项通过，其中 8 项真实动力学用例另在 CUDA 通过；旧 HOST 与原生 XML 接口的针对性回归 20 项通过。[同模型验收用例](../../tests/sim_v1/test_mujoco_model.py)

整体公共接口仍有独立验收项。CUDA 同输出 P95 已测，Graph 重放局部失败待测；工具压布的切向受载恢复与双方故障已通过，跨步长误差超出预设门槛。[CUDA 性能记录](interactive2-device-benchmark.md) · [工具压布误差与诊断](interactive2-pr07-coupled-host.md)

| 场景 | 已验证入口 | 验证内容 |
| --- | --- | --- |
| 单固定基机械臂 | `SolverArticulation` 的 `host_robot`、`host_batch` | 对齐原 HOST 每步状态、驱动和接触力。两者均完成弱前馈 1000 步，强前馈在第 593 次尝试遇限位，最后确认时间为 0.592 s。 |
| 刚体与固定支撑面 | `RigidHostSolver` | 程序化质量、偏心惯量、零摩擦球面法向冲量。内部与外部查询的状态、冲量相同。外部包绑定求解器、世界、代次、步、输入及容量，只能使用一次。 |
| 模型导入与浮根 | `read_urdf`、`read_mjcf`、`read_usd`、`add_floating_urdf` | 验证所支持的坐标、尺度及自由度映射。普通和折叠浮根通过 `host_floating` 运行，两个子关节场景的位形长 9、速度长 8。 |
| 固定关节树设备执行 | `DeviceTyx` | 使用原固定树 FP32 内核，显式选择解释器或 CUDA。设备帧给出有效步长和本次读回的原生力。此路径显式选择 `joint_limits="metadata_only"`。 |
| 机器人与有限固定支撑 | `DeviceContacts` | 验证一个真实机器人与一个有限支撑构成的顺应接触、设备几何、HOST 材料载荷装配、容量及提交故障。实际完成解释模式与 CUDA 三步同定律对照。 |
| 两个机械臂与自由箱体 | `CoupledRobotSolver` | 同一个 HOST 世界共同推进双方关节与箱体，与旧多机器人工厂逐步比对，包含越限拒步和重新开始。 |
| 工具与布 | `ClothCoupling`、`CoupledClothSolver` | 运行共同中点接触、抬起、拖动、退出和释放轨迹。检查节点与工具的力矩、带载恢复的下一步及任一参与者失败时的发布边界。 |
| 三个独立世界 | `IndependentWorlds(workers=3)` | HOST 线程独立推进。中间世界失败后帧号为 11、10、11。纠正控制后只重试中间世界，另两个世界保留原回执。旧批量入口继续保留 11、10、10 的顺序失败语义。 |
| 下游观测 | `FrameReader`、`scene_frame_from_sim` | 将同一已提交帧交给独立消费者和实际 LiveSceneViewer。打开查看器保持状态轨迹一致，拒步没有新帧，重置可识别。 |

## 安装后复现

在项目目录外使用安装了 wheel 的 Python。第一条验证单固定基机械臂，第二条从临时 URDF 建两个机械臂，并报告真实箱体接触、拒步与恢复。

```console
python -I -m phymeo.sim.arm_host --adapter host_robot --case weak
python -I -m phymeo.sim.coupled_host
```

使用示例及限制见[首版机械臂](interactive2-host-solvers.md)、[刚体接触](interactive2-pr05-rigid-contacts.md)、[设备关节树](sim-device-tyx.md)和[耦合场景](interactive2-pr07-coupled-host.md)。

## CUDA 固定树性能

NVIDIA GeForce RTX 4060 Laptop GPU，驱动 566.07。每个入口、每一轮先预热 100 步，计时 1000 步，两入口轮换先后，共五轮。两者都逐步读回位形、速度、驱动力、总广义施力、帧号和时钟。所有轮次的完整输出逐位相等。详见[同输出基准](interactive2-device-benchmark.md)。

| 指标 | 原编译入口 | 新场景接口 |
| --- | ---: | ---: |
| 吞吐中位数（步/秒） | 902.65 | 799.13 |
| 吞吐范围（步/秒） | 734.50–955.01 | 692.48–905.95 |
| 每 1000 步已计数 D2H 字节 | 80 000 | 80 000 |
| 每 1000 步已计数同步 | 2 000 | 2 000 |

逐轮配对耗时比的中位数为 1.0542。整卡显存以 nvidia-smi 轮询，50 个样本介于 50 至 144 MiB，显卡总容量为 8188 MiB。读数包含其他进程，无法由此推算引擎独占峰值。基准含每步同步读回，适用两关节单世界的调试和观测负载。

`DeviceTyx` 提供 JIT/cache 路径，`precompile=True` 在分配前拒绝。需要无编译器部署时，使用 `ModelBundle.load()` 和 `AotDevice`。SM89 固定树已通过独立环境千步复验；MUSA 未做该项硬件实测。[下载模型包与复现命令](interactive2-scene-acceptance.md)

相同的五轮千步协议在 CPU 上运行 TYX 解释模式也得到逐位相同的输出。原入口与新入口的吞吐中位数分别为 27.56 和 27.34 步/秒。上述性能数据仅适用于各自的硬件与轨迹，本轮没有预设相对于旧入口的速度门槛。

另用 4000 步对照核对进程显存和传输预算。新旧入口均读回 320 000 字节、显式同步 8000 次，轨迹逐位一致。Windows 按实际 Python 进程采得两条路径的专用显存峰值均为 94.79 MiB，共享显存均为 74.0 MiB。旧路径有 4 个有效样本，新路径有 5 个，采样间隔内的瞬时峰值仍不可知。[逐轮结果与原始报告摘要](interactive2-performance-results.json)

最终 wheel 从代码提交 `c08a9d40` 构建，SHA-256 为 `4f8bbf5c9e9da9e0c2a23a47af67fab03964e5659b45837e7e10095ecda2d3bb`。在新环境和源码目录外运行，两臂与箱体共同推进 5 步，真实关节限位拒步保留整帧。整场重置后在代次 1 完成第 1 步。原 `ContactSceneBuilder` 在同一 wheel 上运行 1000 步，末帧两个关节值为 0.017465404765889078 和 0.027834475119036316，与冻结基线一致。相关导入、浮根和接触 HOST 回归通过 131 项，单独的原网格 CUDA 回归也通过。

## 两种设备接触入口

* `RigidTyxSolver(model, mode="cuda")` 接收与刚体 HOST 完全相同的声明、输入状态和接触包授权规则。已实测无自旋质心球与固定水平面、零摩擦、零恢复系数。质心预测、宽相与冲量响应在所选 TYX 后端运行，球面见证点由现有 HOST 窄相确定。解释模式与 CUDA 各通过 13 项，包含连续 100 步支撑、外部包单次消费、过容量与错误帧。请求步长绑定公开 FP64 时钟，物理推进和冲量转力使用实际 FP32 步长，两者在诊断中可查。
* `DeviceMuJoCo.from_xml(..., mode="cuda")` 由 MuJoCo 3.3.7 在 CPU 编译，再通过 MuJoCo-TYX 执行原生约束。解释模式的 15 项和 CUDA 的 3 项真实动力学用例通过。共用一份无驱动滑轨 MJCF，比对源摘要、关节坐标、质量及四步运动。带执行器的模型保留 MuJoCo 原生控制语义。此 API 与前述刚体接触包各有独立的物理定律和输入类型。[模型与接触能力说明](sim-device-contact-native.md)
