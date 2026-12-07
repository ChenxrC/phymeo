# PR07 真实耦合 HOST 入口

本批有两条明确分开的物理通路。`CoupledRobotSolver` 将至少两棵固定根机器人树和有限刚体交给既有 `MultiRobotScene`，在共同入态上采样接触、每个实体积分一次、整帧提交。`CoupledClothSolver` 将既有 `CompliantClothContactProgram` 的机器人与布料中点耦合步接入统一提交权限。两条通路都没有以多个独立 `step()` 拼接成同世界接触。

## 安装后在源码目录外运行

在已经安装包含本批源码的 Phymeo 环境中，从任意非源码目录运行：

```console
python -I -m phymeo.sim.coupled_host
```

这个包内模块不读取 `tests/`、项目工作目录或 `PYTHONPATH`。它用标准库临时目录写入两份自有 URDF，分别声明一条 2 kg 的固定根 X 向滑轨机械臂和有限球形工具，再添加一个 1 kg 的动态箱体。两份 URDF 在 `finalize()` 后删除，真实 owner 直接使用已冻结导入数据。只依赖 Phymeo 的普通 HOST 安装，不需要 MuJoCo、TYX、GPU 或机器人外观包。

案例的 world 为 17，Q/V/D 为 9/8/2。两臂之间显式排除碰撞，两臂与箱体分别有真实弹性接触。它逐步提交五个 1 ms 控制步，读回关节与箱体 q/v、接触广义力和同一原生步编号；之后施加有界电机前馈并请求一个越过关节界限的 2 s 大步，检查整个确认观察不变。最后重建物理 owner、取得新 generation 的合法初态，再实际推进一步。输出是一行 JSON，包含输入 SHA、五帧记录、原始拒绝原因、`rejected_frame_unchanged`、`reset_generation` 和 `recovered_tick`；任一断言不成立则非零退出。这个大步是拒步演示，不是有效运动建议。

`tests/sim_v1/test_coupled_robot.py` 的 `test_installed_example_uses_self_contained_sources_and_real_recovery` 可在源码验证同一入口函数。它不能替代 wheel 安装后从外部目录用 `-I -m` 的实际验收。

## 双臂与箱体的公共声明

```python
from phymeo import sim

b = sim.ModelBuilder(world_key=17, gravity=(0, 0, 0))
left = b.add_urdf("left.urdf", name="left")
right = b.add_urdf("right.urdf", name="right")
for arm in (left, right):
    b.set_drive(arm, kp=0, kd=0, effort_limit=20)
box = b.add_body(
    sim.RigidBody((sim.Shape("box", sim.Box((0.125, 0.125, 0.125))),),
                  sim.ShapeMass(512)),
    name="box", base_position=(0, 0, 0.25),
)
b.add_coupled_pair(left, right, excluded=True)
for arm in (left, right):
    b.add_coupled_pair(arm, box, material=sim.RobotContactMaterial(2000, 0, 0))
model = b.finalize()
a, out, control = model.state(), model.state(), model.control()
with sim.CoupledRobotSolver(model) as solver:
    control.set_joint_targets(left, feedforward=[0.5])
    receipt = solver.step(a, out, control, 0.001)
    if receipt.accepted == (True,):
        a, out = out, a
    observed = solver.observe()
```

此片段的 `left.urdf`、`right.urdf` 需由调用者提供；无外部资源的完整案例使用上一节的包内入口。

`add_coupled_pair(first, second, *, material=None, excluded=False)` 使用同一 builder、同世界的两个 `AssetHandle`。`CoupledPair` 冻结后进入 `Model.coupled_pairs` 和模型身份。当前多机器人 owner 要求所有实体组合均有材质或显式排除，不能把漏声明解释成默认接触。这里使用旧引擎的弹簧/阻尼/正则摩擦 `RobotContactMaterial`，不是 PR05 冲量通路的 `ContactMaterial`。

当前边界是单世界、CPU FP64、2 至 64 个实体、至少两棵固定根标量机器人树；机械臂 Q/V 与驱动坐标须能对应，关节位置区间有限。自由刚体只接一个与 body 坐标对齐、以质心为原点的球或盒碰撞体，惯量须为实际对角惯量；球采用均匀球惯量。其他资产、跨世界、自由根机器人、布料、多个刚体碰撞形状、偏心/非对角惯量以及与 `rigid_pairs` 混用都会在绑定时拒绝。通用程序化质量声明能保存更宽的数据，并不意味着此 owner 能执行它。

`observe().frame` 是统一确认帧；`observe().native` 保留原生机器人行、刚体行、入态、命令、接触双方及载荷。构型对应 `frame.time`，力和命令对应 `native.load_time_s` 的共同入态，不能称为输出姿态处重新检测的力。返回的数组头和缓冲均与 owner 独立。`drive_effort`、`contact_effort` 按 V 顺序排列；刚体力矩参考其质心，世界坐标。拒步后返回上次确认观察；无法证明物理 owner 未推进的异常标为 UNKNOWN，必须 `reset()`，旧 State 不再具有推进资格。

## 工具—布料的共同中点通路

```python
from phymeo import sim
from phymeo.experiments.convex_tool_transfer import H, LIMITS, build_tool_transfer

case = build_tool_transfer()
declaration = sim.ClothCoupling(case.program, case.initial,
                               world_key=17, effort_limits={"arm": LIMITS})
model = declaration.model
a, out, control = model.state(), model.state(), model.control()
with sim.CoupledClothSolver(declaration) as solver:
    control.set_joint_targets(declaration.robots["arm"], feedforward=[0, 10])
    receipt = solver.step(a, out, control, H)
    if receipt.accepted == (True,):
        a, out = out, a
        checkpoint = solver.checkpoint()
        observation = solver.observe()
        cloth_positions = observation.native.domains["sheet"].position
        restored_input = solver.restore(checkpoint)
```

`ClothCoupling` 封存真实 program 签名、完整初态、驱动限幅与子步配置。Model 的 Q/V/D 只排列机器人坐标；粒子位置/速度通过同一 `CoupledObservation.native.domains` 返回，不挤进 `joint_q`。本绑定仅支持实际 HOST 凸工具面与布料的 history-free 中点程序；其他接触域/隐藏历史路径明确拒绝。当前只有前馈驱动，声明的 PD 为零。可选 `particle_force` 是全节点有限外力数组，进入同一个真实物理步。

所有子步真实诊断保留在 `observation.diagnostics["substeps"]`；`force_phase="substep-midpoint"`，`force_time_origin_s` 和 `substep_dt_s` 标明时相。机器人接触广义力是等长子步载荷平均；布节点力、工具反力和各施力点保留在 `hull_tools`。计算冲量时使用各自子步时长；力矩必须移到同一世界参考点后比较。

`checkpoint()` 保存同 owner 的全部机器人/粒子确认态及诊断。`restore()` 验证发行对象及全部内容，恢复所有域并生成新 generation；不支持手工拼装、跨 owner 或落盘后重建的 token。此路径依赖已声明的无隐藏历史程序，不代表任意后端恢复能力。任一域的候选失败不发布另一域；整个已确认帧保持。多机器人 owner 当前提供重建式 `reset()`，没有声称提供这份布料 checkpoint 协议。

## 验证与未覆盖能力

针对性测试在 `tests/sim_v1/test_coupled_robot.py` 和 `test_coupled_cloth.py`：两臂与箱体对照既有共用 owner 的逐步真实 q/v/载荷；工具布料对照原中点推进与原完整提起、拖动、撤离控制序列；共同参考点的双方力/力矩；受载恢复；候选两侧故障和提交后异常；typed 观察指纹及复制隔离。

首轮运行发现观察的 tuple 键不适用于配置指纹、以及 `RobotInputs` 缺少 force/torque 的构造问题，均已作针对性修复；本文件不预报复验结果。实际 HOST/安装后验收以本批运行记录为准。

这里没有验证 GPU 耦合，也没有接通“两臂 + 箱体 + 布料”共同 owner。旧多机器人通路不具备粒子/布料域，布料中点通路不等同于任意导入多机器人碰撞图；不能用两个 solver 独立推进冒充该组合已支持。
