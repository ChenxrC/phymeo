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

## V21 持续切向承载的实际验收

用同一个四节点软布、有限矩形托盘、摩擦系数 0.75 和两轴恒力 (0.5, 4.384) N，推进到 0.0625 s。以相同物理时刻比较 32、64、128 步的状态和双方累计接触冲量。验收前登记的判据同时要求绝对误差达标，并要求再次减半步长的误差小于前次的 0.6 倍加舍入底限。数值门槛仅适用于本场景。[测试与固定判据](../../tests/sim_v1/test_coupled_cloth_v21.py)

| 量 | 粗步对四分之一步的最大差 | 预设上限 | 两次减半的误差比 |
| --- | ---: | ---: | ---: |
| 位置 | 0.333844 mm | 0.010 mm | 0.3630 |
| 速度 | 0.0904551 m/s | 0.001 m/s | 0.8071 |
| 累计接触冲量 | 0.000231558 N·s | 0.000010 N·s | 0.2951 |

**首次验收 3 项通过、1 项失败。** 三条轨迹在入步、中点和终点检查时均无材料穿透。第 16 步已积累非零切向冲量，恢复后连续 16 步的机器人与布料状态、速度、接触记录及累计冲量均与原轨迹精确一致。机器人和布料分别在真实载荷交换后注入故障，两次均保留原确认帧，重试结果与干净轨迹相同。失败项是上表的跨步长比较，可用以下命令单独复现：

```console
python -m pytest -q -s tests/sim_v1/test_coupled_cloth_v21.py
```

局部诊断取第 3 步的受载状态，在其附近 2.87 nm 内构造等高支承。保持速度、材料与控制不变，逐次缩小两个顶点的相对高度扰动。扰动从 1 µm 减至 0.1 nm 时，实际承载点从节点 3 切换到节点 2，单节点接触力分量的差仍约 0.249 N；相应弹性力差从约 4.83 µN 降至 0.483 nN。该试验在固定状态上直接求力，确认当前最近支承选择存在局部载荷跳变。其对整段轨迹误差的贡献仍待定量。原始诊断结果 `cloth-support-01.json` 的 SHA-256 为 `9a16d023d901681d72f8d7029baa143786b704e13d1b0a4454b1855c7a6016e3`。

## 2026-12-08 H07：有限凸面压力分布复验

本节追加后续结果，保留上一节最近支承模型的失败证据。`LinkHullTool` 新增显式 `load_distribution="finite_face_pressure"`：每布三角原有刚度 K [N/m] 除以该三角冻结的参考面积 A_ref，得到固定压力刚度 [Pa/m]；在有限凸面上裁剪当前三角的法向投影，逐积分点使用实际间隙、共同中点速度、原法向阻尼和正则摩擦。权重是当前投影面积相对 A_ref 的比例，部分覆盖不会重新归一，布面拉伸也不会被归一消去。布料和工具在同一材料作用点承受等反向力，工具力矩再映射到真实关节。诊断显式给出模型名称、参考面积、压力刚度和各点间隙。

这是有限凸面的顺应基础模型，边线或点的压力面积为零，投影退化为边线的侧面不重复受力。原 `nearest_support` 仍是 `LinkHullTool` 默认值，保留完整点/边/最近面弹簧及旧载荷语义。正宽度和正布厚度的原参数合同未变；硬核零间隙、材料厚度相交和不能证明全程严格分离的路径仍拒绝，不把这些拒绝解释成合法贴触卸载。未知模型名称拒绝。凸面提取与裁剪仍为 HOST，点上力定律可交原 `TyxNormalLayer`；这不构成 GPU 耦合推进的验收。

`build_tool_transfer()` 只增加上述显式模型选择。原 V21 四节点几何、质量、刚度、层宽、材料、摩擦、载荷 (0.5, 4.384) N、时间终点、32/64/128 步、比较时相和所有判据均保留；`test_coupled_cloth_v21.py` 未修改。新旧结果来自不同、已明确命名的空间载荷分布模型，不能称为旧最近支承模型已通过。新模型仍与自身 h/4 轨迹作原定比较，并另以旧模型支承跳变作为负控。

父执行进程的 `artifacts/interactive2-overnight-20261208/h07-01.log` 已完成，结果为 **38 passed，2 TYX deselected，71.60 s**。该组包括新分布的独立解析/连续性/离边测试、旧默认模式回归以及原 V21 四项。V21 的实测前后如下：

| 量 | 旧模型 h 对 h/4 最大差 | 新模型 h 对 h/4 最大差 | 原绝对门槛 | 新模型两次减半误差比 |
| --- | ---: | ---: | ---: | ---: |
| 位置 [m] | 3.33844e-4 | 4.614467224e-7 | 1e-5 | 0.210249115 |
| 速度 [m/s] | 9.04551e-2 | 3.184023850e-5 | 1e-3 | 0.199504971 |
| 累计接触冲量 [N·s] | 2.31558e-4 | 1.506592909e-6 | 1e-5 | 0.200056239 |

三项绝对误差均达原门槛，三项误差比均小于原 0.6 加舍入底限。三网格材料最大穿透均为 0，最小材料间隙均为 0.011525 m，有限托盘边缘余量最小约 0.0299995361 m；后半段切向冲量分别为 5.777675731e-4、5.777815398e-4、5.777838572e-4 N·s，持续承载并非零接触轨迹。最大双方合力残差 1.11023e-16 N、共同世界原点力矩残差 5.20418e-18 N·m；布料/机器人独立动量残差分别不超过 1.52043e-19 / 2.16841e-18 N·s。

受载 checkpoint 在第 16 步，已累积切向冲量 5.036661027e-4 N·s；恢复后再推进 16 步，全部原生机器人/节点位姿与速度、接触诊断、逐步与累计冲量精确重放，generation 为 1。两侧真实交换后的故障分别发生于第 17 步；当步布料冲量为 (3.609596526e-5, -5.685297149e-11, 7.499997202e-4) N·s，工具反向。机器人与布料故障均保持原确认帧和控制，干净重试精确一致，恢复到第 17 步。该证据支持本限定 HOST 案例的 H07/V21，不外推到任意柔体、任意凸体模型、GPU 帧事务或隐藏历史恢复。

复验入口如下，`-s` 在同一次运行输出 `V21_METRICS`，无需再次跑物理轨迹取数：

```console
python -m pytest -q -s -m "not tyx" -o junit_family=legacy tests/collision/test_finite_face_cloth_pressure.py tests/collision/test_articulated_hull_cloth.py tests/sim_v1/test_coupled_cloth_v21.py tests/sim_v1/test_coupled_cloth.py
```

H07-01 之后另补单积分点面积比大于 1 的 HOST/TYX 兼容回归：以固定参考面积和 100 倍当前投影面积、非零法向/切向速度、阻尼和摩擦，独立核对完整合力、质心力矩、节点力、广义力和功率。为保持原 native 接口的 fraction≤1 合同，将超出单位的面积权重并入该点的 k，原物理权重仍保留在诊断中；法向、阻尼与摩擦随同一个真实幅值缩放。此补充尚不计入上面的 H07-01 运行结论，其实际 HOST/TYX 结果应另记。native 力批处理测试入口为：

```console
python -m pytest -q -s -m tyx tests/collision/test_finite_face_cloth_pressure.py
```

后续记录：`h07-02.log` 的 HOST 补充为 29 passed。`h07-03.log` 的 interpret 力批处理首次为 2 passed、1 failed：失败是新测试误把 HOST FP64 的解析比较预算直接用于已声明 FP32 的 native 力。该运行实际合力为 (201.5999994278, 0, -672.0000190735) N，HOST 解析值为 (201.6, 0, -672) N，不能据这组观测反向制定新容差。

修正后的测试保留 HOST 精确解析门。native 测试记录真实 `evaluate` 输入，并继续调用原 native 算子；先独立求出 FP32 打包输入的解析逐站力，再用此特定轴对齐、正阻尼、低速正则摩擦分支最多 8 次舍入推导 `gamma8 = 8u / (1 - 8u)`，其中 `u=2^-24`。输入打包误差另行计算；每站的 N 预算按实际材料权重和力臂传播到节点力、合力、N·m 力矩、驱动 N 和 W 功率。该测试修正没有修改产品物理或原 V21 门槛，复验结果须以随后运行记录为准。

`h07-04.log` 的 interpret 三例随后全部通过。`h07-05.log` 的 CUDA 首轮为 2 passed、1 failed：大面积比和旧模式用例通过，普通新分布用例仍误用了 NumPy 默认相对容差 `1e-7` 配 `2e-12 N`。其节点 1 的 x 向合力为 -0.0541123603285 N，HOST 为 -0.0541123484326 N。由于节点力是多个逐站载荷的有符号加和，不能用这个较小合力的相对误差替代逐站 FP32 误差预算。

该普通用例也改用独立、含抵消的区间传播：真实输入先量化为 FP32；逐站 gap/阻尼减法、乘法和正则滑移除法各按 `u/(1-u)` 扩张结果区间。此用例显式验证轴对齐法向和距离滑移分支至少两倍的余量，故不把分支变化或未覆盖的算子误差藏进容差。实际 native 点力须先落在区间内，再通过同一材料权重与实际力臂传播单位为 N、N·m、W 的绝对预算。HOST 解析门、原 V21 门及产品代码均未因这次精度测试修正而改变；最终 interpret/CUDA 复验另记。

最终复验已完成：`h07-06.log` 为实际 CUDA **3 passed、29 deselected，1.56 s**；`h07-07.log` 为 interpret **3 passed、29 deselected，1.27 s**。三例分别覆盖新模型的普通逐站力与材料映射、大面积比且非零阻尼/摩擦的完整合力和力矩，以及既有旧模式真实批处理。原 native 算子确实执行，测试同时核对完成的 batch 数；新增两个用例的几何和材料映射仍在 HOST，不据此宣称 GPU 耦合状态积分、GPU 碰撞裁剪或 GPU checkpoint 已验证。完整三例的入口为：

```console
python -m pytest -q -s -m tyx --tyx-mode cuda tests/collision/test_finite_face_cloth_pressure.py tests/collision/test_articulated_hull_cloth.py
python -m pytest -q -s -m tyx --tyx-mode interpret tests/collision/test_finite_face_cloth_pressure.py tests/collision/test_articulated_hull_cloth.py
```

本轮结论由三类独立证据组成：H07-01 的原 V21 HOST 轨迹/受载恢复/双侧交换后故障全部通过；H07-02 的大面积比 HOST 解析回归通过；H07-06/07 的 native FP32 点力及力矩映射通过。最初的空间支承跳变失败、两次精度断言口径失败和相应修正依据均保留于上文及原日志，验收没有改动原 V21 输入或门槛。
