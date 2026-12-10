# Phymeo 的 MPM-TYX 求解器

`mpm_tyx` 注册在 `phymeo.sim.solvers.SOLVER_REGISTRY`。Phymeo wheel 内含从 Newton-TYX 工作树移入的 8 个隐式 MPM 计算模块，覆盖网格装配、材料流变、接触和粒子更新。计算入口固定使用 TYX。Newton 提供模型和状态，原版 Newton 的这些数组和 CUDA 流由 Warp 管理。求解器可以直接使用原版 Newton 1.2.0rc3，无须设置 `NEWTON_MPM_BACKEND`。来源哈希与保留的许可证见 [MPM-TYX](../../src/mpm_tyx/)。

## 从公共入口推进粒子

```python
from phymeo import sim

builder = sim.ModelBuilder(gravity=(0, 0, -9.81))
builder.add_particle((0, 0, 2), inverse_mass=1, radius=0.02,
                     mpm_material={"friction": 0.6})
builder.add_ground_plane()
model = builder.finalize(device="cuda:0")
a, out, control = model.state(), model.state(), model.control()
with sim.solvers.create_solver("mpm_tyx", model) as solver:
    receipt = solver.step(a, out, control, dt=0.01)
    if receipt.status is not sim.StepStatus.ACCEPTED:
        raise RuntimeError(receipt.reason)
    a, out = out, a
```

当前公共入口绑定一个 FP32 CUDA 粒子世界，支持稠密网格及固定容量网格。粒子的 `mpm_material` 定义本构参数，地面高度和摩擦通过建模接口设置。位置、速度和材料历史一起连续推进。公共粒子状态使用 NumPy，因此每次成功步进都会读回位置和速度。距离约束、固定粒子、非零外加粒子力、碰撞恢复系数、外部接触表和手动覆写已发布状态均会报错。设备推进结果不确定时返回 `UNKNOWN`，应从初态新建求解器。

复现使用 Python 3.12、Newton 1.2.0rc3、Warp 1.13.0、TYX 0.2.0a2（`7d7106f`）和 RTX 5060 Laptop。将 Phymeo、Newton 和 TYX 的配套 wheel 放在同一目录后，执行 `python -m pip install --find-links ./wheels "phymeo[mpm-tyx]"`。该可选依赖包含 TYX 的 CUDA 运行组件。运行 [沙块实例](../../examples/implicit_mpm_sand.py) 或回归测试：

```sh
python examples/implicit_mpm_sand.py
python -m pytest -q --require-tyx --tyx-mode cuda tests/test_mpm_tyx_source.py tests/test_implicit_mpm_tyx_session.py tests/sim_v1/test_solver_implicit_mpm.py
```

同一组 1,728 个粒子在相同平面上推进 25 步，每步 0.04 s。注册入口与直接运行原 Newton-TYX 工作树所得的末帧位置和速度逐元素相同，平均高度为 0.2554825 m。使用独立虚拟环境安装 Phymeo、原版 Newton 和 TYX 的 wheel 后，注册入口复现了同一组末帧数组。独立以原版 Newton/Warp 运行相同输入，末帧按粒子三维距离计算的位置 RMS 差为 4.97×10⁻⁷ m，速度 RMS 差为 7.16×10⁻⁷ m。

## GPU 常驻会话

已有 Newton 场景可直接复用两份设备状态。先调用 `ImplicitMPMTyxSession.register_custom_attributes(builder)`，再添加粒子和碰撞体。此入口仅在调用方读取数组时将粒子数据传回主机。

```python
from mpm_tyx import SolverImplicitMPM
from phymeo import ImplicitMPMTyxSession

model = builder.finalize(device="cuda:0")
config = SolverImplicitMPM.Config()
config.grid_type = "fixed"
config.voxel_size = 0.25
config.grid_padding = 16
config.max_active_cell_count = 2400
session = ImplicitMPMTyxSession(model, config)
for _ in range(90):
    state = session.step(1 / 60, substeps=2, project_outside=True)
```

以上容量与网格边界用于 15,625 粒子的颗粒撞块。固定网格以初始粒子包围盒为基础，向每侧扩展 `grid_padding` 个体素。为其他场景选择能覆盖运动范围的边界和足够的活动格容量。活动格及其编号在设备上逐步更新。容量不足时，设备报告实际数量并按容量截断。

`dt` 为本次调用推进的总时间。上例每次调用推进两个 1/120 秒的物理步，分格、接触、迭代、粒子更新及碰撞投影在同一张 CUDA Graph 内执行。相同设置热身后，每帧在同一条 CUDA 流提交一次图。一个子步也可以，两份状态缓冲区各录一个方向。首次建模、图录制及用户主动读取结果属于单独阶段。运动碰撞体和粒子输入请原地更新，保持被图引用的数组存储有效。改变时间步、子步数或投影选项会触发重新录图。

## 动态稠密网格

省略配置时会话使用动态稠密网格。以下示例在步进结束后读取粒子位置。

```python
from phymeo import ImplicitMPMTyxSession

model = builder.finalize(device="cuda:0")
session = ImplicitMPMTyxSession(model)
for _ in range(25):
    state = session.step(0.04)
positions = state.particle_q.numpy()
```

一个会话持有一个求解器、两份 GPU 状态和上一时间步的应力与接触冲量。每一步交换状态缓冲区；需要保存某帧时应复制所需数据。对运动平台的位姿与刚体速度更新写入 `session.state`。调用 `session.collect_collider_impulses()` 可读取当前接触冲量、坐标和碰撞体编号。通用事务式 `Stepper` 的回滚需要同时恢复材料历史和接触历史，当前通过独立的常驻会话持有这些历史。

颗粒料与碰撞体碰撞后需要额外投影的案例调用 `session.step(dt, project_outside=True)`。投影在当前时间步更新粒子的位置、速度和速度梯度，然后会话发布状态。默认步进保留 Newton 单独调用 `SolverImplicitMPM.step` 的语义。已归还的 FEM 临时缓冲区由会话复用，缓存上限为 64 MiB。

## 迁移工作树的历史对照

下表在 RTX 5060 Laptop、Warp 1.13.0 和 Newton 1.2.0rc3 上测得。误差为末帧各粒子三维差的 RMS。时间取三个独立进程的单步中位数的中位数，各工况去掉首步，在公开调用前后同步 CUDA，计时进程不逐帧读回粒子轨迹。

| 原 Newton 工况 | 位置误差（m） | 速度误差（m/s） | 原 Newton/Warp（ms/步） | Phymeo + MPM-TYX（ms/步） |
|---|---:|---:|---:|---:|
| 沙块，1,728 粒子，25 步 | 4.20e-7 | 6.34e-7 | 10.52 | 46.75 |
| 移动平台，64 粒子，直接读取刚体速度，15 步 | 2.12e-8 | 1.41e-7 | 14.97 | 45.91 |
| 同一平台，用位姿差分计算速度，15 步 | 3.37e-8 | 1.74e-7 | 14.86 | 48.69 |
| 颗粒料与方块，15,625 粒子，90 步 | 2.66e-5 | 1.85e-4 | 20.46 | 60.38 |
| 沙、雪、泥混合，7,959 粒子，90 步 | 2.17e-4 | 5.09e-4 | 20.51 | 62.60 |
| 有限弹性颗粒，5 MPa，9,261 粒子，90 步 | 6.12e-3 | 1.98e-2 | 17.82 | 64.46 |

有限弹性颗粒与方块接触时，跨后端位置 RMS 差大于原版三次单间隔初值扰动（0.0224–0.274 mm）。从相同第 45 帧单步重启，5 个网格点到方块 X、Y 两面严格等距，两端选取的最近面不同。诊断中仅换这 5 个法线，单步最大位置差从 2.37 mm 降到 0.000238 mm。保持两个后端相同，将方块沿 X 平移 1 mm，90 帧位置 RMS 差为 0.0126 mm，原版三次扰动为 0.0119–0.0126 mm。常规 Phymeo 步进使用 TYX 自己计算的法线。

原版 Warp 保持未平移的场景和精确相同初值，仅改用自身的 `median` 包围盒树构造器，有限弹性工况的末帧位置 RMS 差为 6.90 mm。

颗粒料延长到 360 步后，末帧粒子位置 RMS 差为 0.655 mm，P95 为 0.234 mm，最大单粒子偏移为 22.2 mm。原版以相同输入重复运行时轨迹一致。将原版初值扰动一个浮点间隔（三个种子），末帧位置 RMS 差为 4.42–4.91 mm。相同场景独立监测到，优化后的设备算法工作区在第 120 至第 360 帧各采样点均为 29 个，共 40.91 MiB。

两次原版运行的采样数据相同。Phymeo 与直接调用 MPM-TYX 的逐帧位置、速度及沙块的末帧接触数组逐元素相同。沙块末帧的质心高度为 0.255493 m，281 个接触的冲量模长超过 0.01 N·s。独立的自由落体测试另检查半隐式重力更新的解析位置和速度，以及两份 GPU 状态的轮换。

GPU 条件迭代图已在上述 CUDA 工况中启用。稀疏体素网格、高阶样条和 HIP 的完整 MPM 路径仍待验证。源码仓库内复现脚本为 Newton-TYX 的 `tools/check_mpm_backend_trajectory.py` 和 `tools/check_mpm_granular_example.py`。

有限元临时池将相近长度的一维 CUDA 缓冲区复用，返回给求解器的数组形状仍是当前请求的粒子数或网格节点数。独立 360 帧测试中它在末帧保留 18.2 MiB 空闲缓存。该优化前后七份轨迹文件的所有采样数组逐字节相同。单步接触法线对照见 Newton-TYX 的 `tools/check_mpm_contact_normal_replay.py`。
