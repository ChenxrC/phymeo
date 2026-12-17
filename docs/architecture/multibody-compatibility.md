# SolverPhyCore 资产兼容性矩阵

2026-12-10，在 Windows、CPython 3.13.13 和 RTX 5060 Laptop GPU 上，用同一套公共接口测试了三个执行后端。发布承诺以表中的物理行为为单位。打开文件、枚举关节和推进后读出正确的力分别需要独立证据。


## URDF 标量关节的位置限位

公共模型和 `SolverPhyCore` 使用相同的关节目录。PHYMEO 的多体动力学模型编译器直接生成限位索引和端点，编译时不需要放宽区间，也不调用 MuJoCo。

| URDF 声明 | 公共模型 | 求解和读回 |
|---|---|---|
| `revolute`、`prismatic`，下限小于上限 | 1 个自由度 | 保留原范围 |
| `revolute`、`prismatic`，下限等于上限 | 1 个自由度，保留轴、关节名及原范围 | 两端相同的限位约束，外载下可能产生小幅偏移。可以读出反力并在运行时放宽限位 |
| `revolute`、`prismatic`，下限大于上限 | 拒绝导入 | 修正源文件。不同端点舍入到同一 FP32 值也会报错 |
| `continuous` | 1 个转动自由度 | 忽略位置上下限，保留单独声明的速度、出力和被动阻尼 |
| `fixed` | 无独立坐标 | 刚性连接 |

### D0.7 限位响应（2026-12-16）

URDF 标量轴默认 `limit_ke=10000`。省略 `limit_kd` 时，编译器按参考惯量计算限位阻尼，
目标阻尼比为 0.7。通过 `StageJoint.scalar_axis` 或 USD 托管标量轴进入相同增益路径的
关节遵循同一规则。连续关节没有位置限位，等值限位仍保留自由度。这个选择不改变
驱动增益、URDF 被动阻尼、接触、摩擦或 mimic 等式的参数。

**覆盖规则**　用
`sim.ArticulationOptions(joint_defaults=(("limit_ke", 2000.), ("limit_kd", 80.)))`
配置整台机器人，或用 `joint_inputs=({"name": "slide", "limit_kd": 80.},)` 覆盖单轴。
单轴优先于整机。只给刚度时按该刚度计算阻尼。要复现旧轨迹，在原有配置中显式加
`limit_kd=10`，并保持转子惯量、驱动和初态一致。只给阻尼时使用默认刚度。
任一显式增益非正时仍使用历史回退值 `(0.02, 1)`，限位仍然启用。

MJCF 关节按默认类和显式属性继承 `solreflimit`、`solimplimit`、
`solreffriction`、`solimpfriction`。显式限位参考参数优先，未声明且未设置物理增益时
保留 MJCF 原生响应 `(0.02, 1)`。对 MJCF 只覆盖物理刚度时仍使用旧的 `limit_kd=10`。
球关节共有一组限位参数，每个自由度分别写入摩擦约束参数。

**计算时机**　`_joint_constraints.py` 的 `JointConstraint.from_gains` 保留缺省标记。
`reference` 取首个自由度的参考逆惯量 `w=dof_invweight0[jnt_dofadr[j]]`，计算
`f=w*(1-dmax)`，其中 `dmax=jnt_solimp[j,1]`。沿用原有保护，若 `w<=0` 或
`dmax>=1` 则取 `f=1`。正常正增益下，令 `k=limit_ke*f`。

| 参数来源 | 归一化阻尼 b | 编译结果 jnt_solref |
|---|---|---|
| D0.7 | `2*0.7*sqrt(k)` | `(1/(0.7*sqrt(k)), 0.7)` |
| 显式正阻尼 | `limit_kd*f` | `(2/b, b/(2*sqrt(k)))` |

派生值随受支持的质量、惯量和转子惯量修改重新计算。计算使用参考姿态，不在每个物理步
重新估计有效惯量。求解器的步长保护仍可能调整实际时间常数，排查时同时检查 `2*dt`。

**设计依据与风险**　旧版沿用 Newton 1.9 的固定物理增益。同样的阻尼作用在不同惯量上，
阻尼比不同。Phyzoic 的 `physics_authoring.urdf` 中，参考惯量约为 0.1025 kg·m²，
旧阻尼比约为 0.035。位置目标 0.8 rad、上限 0.25 rad、最大力矩 20 N·m 时，
原生 CUDA Graph 在 1 s 采样仍达 0.27723 rad。D0.7 的参考参数约为
`(0.020454, 0.7)`，同一采样约为 0.25200 rad。

选型试验在 CPU LLVM 上用三档转动惯量、三档滑块质量、三连杆和七轴链，分别取
0.5、1、2、4 ms 步长，持续施力 3 s。达到稳定判据的工况从 7/32 增至 32/32。
判据要求所有受力轴停在目标限位侧，速率不超过 0.05 rad/s 或 0.005 m/s，
反力平衡误差不超过 5%，末段连续满足至少 100 ms。逐工况对比旧值，D0.7 的最大越界量
中位降幅约 54%，峰值反力中位增幅约 24%。D1.0 的峰值反力中位增幅约 58%。
软限位允许瞬态越界。宿主每秒采样一次，通过该用例不能证明每毫秒都在 0.27 rad 内。

单独用本地 P2PE C ABI 和同一 URDF，原生 PhyCore CUDA direct 每 1 ms 采样，持续 1 s。
固定组在 `solver_options` 设置 `robot_joint_limit_kd=10`，D0.7 组省略该参数。
两组保持驱动参数、被动阻尼 0.1、摩擦 0.05 和转子惯量 0.01 不变。

| 设置 | 位置峰值与时刻 | 1 s 位置 | 1 s 速度 | 约束力矩绝对值峰值 |
|---|---|---|---|---|
| 固定阻尼 10 | 0.37679 rad，73 ms | 0.27723 rad | 1.62648 rad/s | 82.62 N·m |
| D0.7 | 0.30793 rad，66 ms | 0.25200 rad | 0.000011 rad/s | 101.36 N·m |

约束力矩包括关节约束对该自由度的合力矩，与电机的 20 N·m 输出上限分开解读。

**复查步骤**　记录轴类型、增益的来源、`armature`、`dof_invweight0`、`jnt_solimp`、
`jnt_solref`、步长和积分器。按物理步对比位置、速度和约束力，分别报告瞬态峰值和稳态偏差。
涉及冲击载荷、姿态相关惯量或大步长时，对比显式阻尼，重新评估默认比值。自动回归见
`tests/test_phycore_joint_parameters.py`、`tests/test_phycore_cpu_runtime.py` 和
`tests/sim_v1/test_multibody_compatibility.py`。宿主复验运行 `PePhysicsJointLimitIntegration`。

### 联动与接触

URDF `mimic` 保留主从轴各自的限位，另建一行关节等式约束。等式默认使用
`eq_solref=(0.02,1)` 和 `eq_solimp=(0.9,0.95,0.001,0.5,2)`。
修改 `limit_ke` 或 `limit_kd` 只影响限位响应。外载下两轴可有微小跟随误差，
`observe_constraints(state, world=...)` 返回的广义约束力包含联动和限位的合力。
局部 reset 后用返回的状态和新分配的输出缓冲继续步进。

多体碰撞材质未设置恢复系数或显式给出零时，保留原接触参数。默认接触
`solref=(0.02,1)`。指定 `0 < e <= 1` 时，PHYMEO 按
`zeta=-ln(e)/sqrt(pi²+ln²(e))` 写入直接格式 `(-2500,-100*zeta)`。
正恢复系数与同次指定的显式 `solref` 互斥。软接触的实际回弹还受步长和阻抗影响。
与 Newton 1.9.0 的 SolverMuJoCo 做数值对照时，应核对实际的几何接触参数，
仅设置相同的 `ShapeConfig.restitution` 无法保证回弹一致。

### 初态和兼容性

相等限位不改写初态。例如 [0.25, 0.25] 的默认坐标仍为 0。若要求从限位处静止启动，应显式设置初始坐标 0.25 和初速度 0。偏离限位启动时可能出现较大的瞬时反力。

旧版会把等限位滑动关节折叠为固定连接。升级后应在提交场景后重新查询关节布局、驱动映射和数组长度，避免沿用旧的后续关节索引。显式 `fixed` 和 mimic 从关节的驱动关系保持原有语义。位置限位与执行器限幅分开处理，P2PE 的 `effort_limit=0` 仍表示不限力。

回归用例见 [初态与浮动基座](../../tests/sim_v1/test_urdf_import.py)、[关节约束](../../tests/test_phycore_urdf_joint_constraints.py) 和 [三后端受力及 reset](../../tests/sim_v1/test_multibody_compatibility.py)。

## 2026-12-11 匿名 MJCF 专项

公共导入器给匿名 body、joint、actuator 和 tendon 分配稳定名称，保留文件中的显式名称和引用。
原始 `actuation/muscle.xml`、`actuation/site.xml`、`collision.xml` 及 `tendon/{armature,damping,fixed}.xml`
在 CPU LLVM、TYX CUDA 和原生 PhyCore CUDA 上分别推进 1 ms。回归逐项比较关节位置、速度和全部刚体位姿，
参考值来自 MuJoCo C 4.1.0。两份空间腱算例的参考构型含重合的路径点。
以下 64 份资产的总数保留原测量日期，此次仅复测上述六份。[专项测试](../../tests/sim_v1/test_mjcf_anonymous.py)


```text
ModelBuilder.add_urdf / add_mjcf / add_usd
    → finalize(device) → sim.Model（句柄、Q/V、独立驱动、编译模板）
    → SolverPhyCore(model) → step(a, out, control, dt=.001)
    → ACCEPTED → 从 out 读关节、位姿、驱动力或接触载荷
```

CPU 使用 mujoco_tyx LLVM。CUDA 默认使用原生 PhyCore，在同一设备上传入 `use_mujoco_tyx=True` 使用 TYX。USD 先由 OpenUSD 解析和组合，再将支持的关节、碰撞体和惯量转换为 PHYMEO 多体编译器的数据。两条 CUDA 执行路径可以绑定同一个冻结模型。

## MJCF 显式接触对与高度场

两个工况都从 `ModelBuilder.add_mjcf` 经 `finalize` 进入 `SolverPhyCore`，以 1 ms 步长推进一次，通过 `observe_constraints` 读取接触双方、世界坐标和作用在第二个几何体上的力。以下为单位质量滑块、重力 9.81 m/s²、初始穿透 2 mm 时的读数。

| 工况 | 接触结果 | MuJoCo Warp 3.8.0.3 支撑力（CPU / CUDA） | MuJoCo Warp 首步关节速度 |
|---|---|---:|---:|
| 球的碰撞掩码为零，显式配对到一个平面，旁边另有一个与球重叠的平面 | 只有指定平面产生 1 个接触，接触点 z = −0.001 m | 16.81950 / 16.81951 N | 0.00700950 m/s |
| 两球分别放在 0 m 与 0.2 m 的台地 | 各产生 1 个接触，z 分别为 −0.001 m、0.199 m | 每球 14.31950–14.31954 N | 0.00450950–0.00450953 m/s |

显式对使用 condim = 1、margin = 0.001 m，高度场使用自动接触。数值回归使用与 mujoco_tyx 移植版本对应的 MuJoCo Warp 3.8.0.3（warp-lang 1.13.0）。CPU LLVM 逐项对照 Warp CPU，两条 CUDA 路径分别对照 Warp CUDA。两个参考进程都从原始 XML 独立编译模型，按几何名称匹配接触。用例容差为接触位置 1 µm，力向量相对 2×10⁻⁵、绝对 2×10⁻⁵ N，关节速度相对 2×10⁻⁵、绝对 2×10⁻⁸ m/s。MuJoCo Warp 4.1.0（warp-lang 1.20.0）也在 CPU、CUDA 上独立复核。三个 PHYMEO 后端相对同设备 Warp 3.8.0.3 的最大竖向力差为 1.72×10⁻⁵ N，最大速度差为 9.32×10⁻¹⁰ m/s，接触点高度逐值一致。相对 Warp 4.1.0，最大竖向力差为 3.63×10⁻⁵ N。MuJoCo C 4.1.0 用于核查 XML 解释和编译常数。

在同设备 Warp 3.8.0.3 基准下，六组首步实测结果如下。力差和速度差取该后端在两个场景、所有接触球上的最大绝对值。

| PHYMEO 后端 | 显式对支撑力（N） | 低台 / 高台支撑力（N） | 最大竖向力差（N） | 最大关节速度差（m/s） |
|---|---:|---:|---:|---:|
| mujoco_tyx CPU LLVM | 16.819494 | 14.319505 / 14.319513 | 9.54×10⁻⁶ | 9.32×10⁻¹⁰ |
| mujoco_tyx CUDA | 16.819530 | 14.319503 / 14.319530 | 1.72×10⁻⁵ | 9.32×10⁻¹⁰ |
| 原生 PhyCore CUDA | 16.819504 | 14.319505 / 14.319531 | 9.54×10⁻⁶ | 4.66×10⁻¹⁰ |

同轮定向回归覆盖原版 H1 的 19 个电机映射与连续三步轨迹，以及两个 CUDA 后端共用一次 finalize 的 1,024 世界接地、分世界施力和局部 reset。40 项全部通过，本次未重跑 64 份资产。

修复前，公共关节树编译器对两个场景中的 1 kg 单轴滑块都用了三轴平均值，平移参考逆质量为 1/3。显式对读出 17.3995 N，台地读出约 14.8133 N。Warp 从 MJCF 编译得到的常数是 1。单变量对照重现了整段载荷偏差。现在独立、轴对齐、惯性系与刚体系重合的简单滑块按质量倒数准备约束权重。偏置关节和斜轴仍走一般雅可比计算。真实质量矩阵的逆继续用于执行器加速度计算。[MuJoCo 简单刚体分类](https://github.com/google-deepmind/mujoco/blob/3.8.0/src/user/user_model.cc#L2567) · [参考逆质量计算](https://github.com/google-deepmind/mujoco/blob/3.8.0/src/engine/engine_setconst.c#L829)

[FP32 参考生成器与原始 XML](../../tests/reference_newton/robot/mjcf_contact/) · [三个后端的回归](../../tests/sim_v1/test_mjcf_terrain_and_pairs.py)

`<pair>` 通过几何名称绑定，支持 default class、condim、五分量摩擦、solref、solreffriction、solimp、margin 和 gap。公共多体路径保留已有约束，要求接触双方属于不同焊接体。`<contact><exclude>` 尚未在此 XML 入口实现。

`<asset><hfield>` 支持内联 elevation、MuJoCo binary 和 PNG（需要 Pillow）。归一化后的网格、四个 size 分量和几何位姿进入碰撞模型。PNG 与内联行序按 MJCF 转换，二进制保留原行序。2×3 不对称数据回归涵盖三种编码及移除外部文件后的模型构建。实跑后端为 mujoco_tyx CPU LLVM、mujoco_tyx CUDA 和原生 PhyCore CUDA。

## MJCF 两文件机械臂

主文件在 base 刚体内引用 `parts/links.xml`。片段包含 yaw、slide 和工具碰撞球，主文件的 yaw_motor 指向片段里的 yaw。公共导入先展开 XML，再生成关节布局和执行器绑定，记录片段 SHA-256。相对 include 优先从主文件目录解析，其次从当前片段目录解析。缺失、空片段、循环或重复引用会报告导入错误。

零重力下选择 `push` 关键帧，电机对 yaw 施加 2 N·m。两文件版和等价单文件版均得到 2Q/2V，工具球半径 0.03125 m，局部中心 (0.125, −0.0625, 0.03125) m。分别在 TYX CPU LLVM、TYX CUDA 和原生 PhyCore CUDA 上推进 1 ms，同一后端的两版关节位置、速度和工具 4×4 世界位姿矩阵逐值一致。下方 64 份历史计数沿用原测版本。

[两文件算例](../../tests/reference_newton/robot/include_arm/arm.xml) · [布局、几何、首步和片段快照回归](../../tests/sim_v1/test_mjcf_include.py)

## 64 份原版资产的默认首步（`0a3de136`）

资产清单和 64 个主文件 SHA-256 与上轮逐份一致。每份资产单独启动进程，保留原文件和配套资源。各格式的公共 `add_*` 返回即计为导入成功；执行后端还须完成模型冻结、绑定、默认初态步进 1 ms，并取得接受回执。两条 CUDA 路径共用一次冻结的模型。

| 格式 | 总数 | 公共导入 | TYX CPU LLVM | TYX CUDA | 原生 PhyCore CUDA | 三后端均通过 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| URDF | 4 | 4 | 4 | 4 | 4 | 4 |
| MJCF | 51 | 6 | 5 | 5 | 6 | 5 |
| USD | 9 | 2 | 2 | 2 | 2 | 2 |
| 合计 | 64 | 12 | 11 | 11 | 12 | 11 |

后端列同时要求有限的关节位置和速度，以及从接受状态经公共 `model.kinematics("asset").published_transforms(out, 0)` 计算的全部具名刚体世界位姿。每个 4×4 矩阵均检查有限值、齐次末行、旋转正交性和行列式 +1。这里检验读回可用性；FANUC 的跨后端数值偏差仍须单独分析。

上轮批量脚本只记录 Q/V。按相同口径，公共导入 12 份，三个后端分别读回 11、11、12 份，三方共同读回 11 份，本轮逐文件通过与失败均无变化。本次新增了整批位姿证据。64 份均使用默认初态；显式选择关键帧的恢复能力由独立的三后端回归验收。

[逐文件哈希、后端结果及位姿数量](multibody-asset-inventory.md)

## 已用物理读回验收的能力

表中的“通过”表示该行所列资产在对应后端实际步进并通过数值断言。“—”表示本行未验收该格式。除触限算例注明的第 2 步外，下表均为首步。

| 物理能力与输入 | URDF | MJCF | USD | TYX CPU LLVM | TYX CUDA | 原生 PhyCore CUDA | 读回与判据 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 固定基座机械臂，转动关节与滑动关节惯性耦合 | arm.urdf | arm.mjcf.xml | arm.usda | 通过 | 通过 | 通过 | 零重力，yaw 施加 2 N·m、推进 1 ms。读回映射到 yaw 的外力矩、两个关节的位置和速度、工具世界位姿 |
| 单位和坐标轴转换 | — | — | arm_cm_y.usda | 通过 | 通过 | 通过 | cm、Y 向上、每质量单位 2 kg。换算后与 SI、Z 向上机械臂对照相同的动力学参考 |
| 二进制层和打包资产 | — | — | 由 arm.usda 生成 USDC、USDZ | 通过 | 通过 | 通过 | 每个文件从公共入口重新导入，使用同一组关节和工具位姿断言 |
| 球与公共地面接触 | arm.urdf | arm.mjcf.xml | arm.usda | 通过 | 通过 | 通过 | 工具球压入 1 mm。每个算例读回 1 个接触，检查双方身份、世界、时刻、接触点高度及对球向上的支撑力 |
| 驱动限幅与关节上限反力 | arm.urdf | arm.mjcf.xml | arm.usda | 通过 | 通过 | 通过 | 滑块从 0.24999 m、+0.5 m/s 接近 0.25 m 限位。80 N 前馈经 3 N 的驱动限幅，第 2 步读回驱动 +3 N、外力 0 N、约束反力约 −19.86 N，速度下降 |
| 外部 OBJ 与关节动力学 | mesh_arm.urdf | mesh_arm.xml | — | 通过 | 通过 | 通过 | 保留外部网格，tilt 施加 2 N·m 后转过约 8.828 × 10⁻⁶ rad。此项覆盖网格资源解析与动力学，对网格间穿透检测另行验收 |
| 浮动基座与标量子关节 | arm.urdf，fixed_base=False | — | — | 通过 | 通过 | 通过 | 基座 7Q/6V，yaw 和 slide 各 1Q/1V。yaw 的外力矩为 2 N·m，yaw 正转，基座产生反作用，四元数保持单位长度 |
| 有比例和偏移的 mimic | mimic_elbow.urdf | — | — | 通过 | 通过 | 通过 | 单独驱动 shaft，gear 跟随 1.5 × shaft − 0.125 rad。读回两个关节和约束反力，按软约束残差验收 |
| 同向 mimic 与相向限位 | 原始 poser 附件 | — | — | 通过 | 通过 | 通过 | 保留 travel_stop 的 [0, 0.04] m 和 guard_slide 的 [−0.04, 0] m，仅主关节接收控制。1 N、1 ms 后分别约 0.918 和 0.818 µm，读出反力；此处测首步，未将其视为固定关节 |
| 平面关节 2 平移、1 转动 | planar 最小回归 | — | — | 通过 | 通过 | 通过 | 初态为 (0.1 m, 0.2 m, 0.3 rad)，初角速度 1 rad/s。首步读回 (0.1, 0.2, 0.301) 和 (0, 0, 1) |
| 标定和安全控制器声明 | 对 arm.urdf 同时加入 calibration、safety_controller | — | — | 通过 | 通过 | 通过 | 关节在软限位内，首步 yaw 与无标签参考一致。这项验收覆盖合法声明能启动，软限位控制律仍待单独定义 |
| 关节等式约束 | — | 对原机械臂加入 yaw 的 joint equality | — | 通过 | 通过 | 通过 | 2 N·m 下首步转角约 7.399 × 10⁻⁷ rad，读回 −1.80 N·m 约束反力 |
| 多个具名自由关节 | — | 一个自由球与一个自由箱 | — | 通过 | 通过 | 通过 | 分别读出两组 7Q/6V，重力作用 1 ms 后两个物体的竖直速度均为 −0.00981 m/s |
| 7 轴机械臂与两指夹爪 | Franka Panda | — | — | 通过 | 通过 | 通过 | 9 个标量关节、8 个独立驱动，保留手指 mimic。给 joint1 施加 2 N·m，验证正向位移、速度、力矩。使用仓内 franka_ros 0.10.1 展开模型，保留惯性和碰撞代理，省略渲染网格及插件 |
| 同构世界、公共地面、局部 reset | — | arm.mjcf.xml × 1,024 | — | 未测 1,024 世界 | 通过 | 通过 | 一次 finalize 后两个求解器共用 model。每个世界接地；分世界施加 −2/0/+2 N·m；仅重置 1023，逐值核对其余 1,023 个及所有世界下一步 |

固定基座机械臂的独立参考来自 MuJoCo C 4.1.0。将同一 MJCF 的重力设为零、步长设为 0.001 s，对 yaw 写入 `qfrc_applied[0]=2`，调用 `mj_step` 后使用 `mj_forward` 刷新位姿。参考关节速度为 (0.00739884393 rad/s, −0.00416184971 m/s)，工具坐标约为 (0.75, −0.50000046, 0.125) m。回归容许速度相对误差 2 × 10⁻⁵、绝对误差 2 × 10⁻⁹，工具位置绝对误差 10⁻⁷ m。接地工况保留重力并添加同位置的平面，MuJoCo C 的首步法向力为 6.185849 N，三条公共路径均约为 6.18591 N。CG 和 Newton 两种 MuJoCo C 配置均复核了该接地参考。

[物理读回回归](../../tests/sim_v1/test_multibody_compatibility.py) · [1,024 世界回归](../../tests/sim_v1/test_replicated_phycore.py) · [Panda 模型来源及修改](../../src/phymeo/builders/panda_assets/SOURCES.md)

## 原版 H1 和 UR10 的端到端验收

两份文件沿用发布资产的初态。场景重力为 −9.81 m/s²，自由落体 1 ms，预期竖直位移 −9.81 µm、竖直速度 −0.00981 m/s。测试对每个关节检查 Q、V，对基座和末端检查刚体变换。每个设备只冻结一次模型，两条 CUDA 路径共享该模型。

| 资产 | 公共模型与编译处理 | 三后端实测 | 验收边界 |
| --- | --- | --- | --- |
| Unitree H1 MJCF，ec724452 | 为未命名的自由根生成稳定名称，解析 joint/site 默认类及电机 class，沿原目录装配 STL，保留 19 个转轴的限位、阻尼和转子惯量 | 26Q、25V、19 个编译后电机。骨盆 z 为 1.09999025 m，左脚踝位置为 (0.03946800, 0.20286000, 0.12579021) m。MuJoCo C 4.1.0 同步长的脚踝 z 为 0.12579019 m | 默认从 qpos0 起算，可以在 add_mjcf 时选择 home。陀螺仪和加速度计保留为导入元数据。公共控制可独立寻址 19 个电机，限幅和驱动实测见下表。IMU 尚未提供采样值 |
| Universal Robots UR10 USD，33ecaab8 | OpenUSD 解析出无约束 D6 根、6 个转轴、1 个固定末端、8 个刚体和 14 个圆柱碰撞体。由 OpenUSD 依据质量和碰撞形状求惯量，无碰撞体的 ee_link 使用 OpenUSD 的小球惯量回退 | 13Q、12V。末端位置为 (1.18429995, 0.25614101, 0.01159019) m。旋转与 USD 世界变换一致。随后给肩关节 0.001 rad 目标，三个后端均通过角加速度断言 | 加速度驱动由 PHYMEO 在主机上依当前关节质量矩阵计算力矩后限幅。未做 PhysX 控制轨迹等价性或性能验收。场景采用 builder 的重力，文件中的 9.8 m/s² 不覆盖场景 |

原版 UR10 的根节点是 `PhysicsJoint`，没有逐轴限位或驱动声明。按通用 D6 的默认六轴自由语义验收，基座在本算例中会随重力下落。[UsdPhysicsJoint 定义](https://docs.omniverse.nvidia.com/kit/docs/omni_physics/107.3/dev_guide/schemas/usdphysics.html)

USD 的关节断裂阈值及 PhysX 求解、休眠和阻尼等设置可以在资产记录的 `options["usd_physics_metadata"]` 查看。当前首步覆盖完整关节树的连续运动，尚未实现该文件的断裂事件或 PhysX 专用调参效果。位姿来自已提交 Q 的正向运动学；两种格式的视觉渲染均未验收。

### H1 的默认初态与 home

同一份原版 H1 文件提供两种可复现的起点。通过实例导入选定起点后，三个后端使用相同的 `model.state() → solver.step(a, out, control, dt=.001)` 循环。全量 reset 恢复该实例选定的初态。以下两行分别用于独立的 builder。

```python
arm = builder.add_mjcf(path, name="h1")                    # 默认 qpos0
arm = builder.add_mjcf(path, name="h1", keyframe="home")   # MJCF 中保存的 home
```

H1 的 home 只填写 qpos。按 MuJoCo C 4.1.0，默认路径使用 `mj_resetData`，home 路径按名字取 id，再调用 `mj_resetDataKeyframe`。两组均为零控制、重力 −9.81 m/s²、步长 1 ms，在所读状态上执行正向运动学。每个设备分别构建默认和 home 模型，两条 CUDA 后端共享对应的冻结模型。逐帧核对全部 26 个位置分量、25 个速度分量及骨盆与双脚踝的世界位姿。

| MuJoCo C 参考 | 初始骨盆 z（m） | 初始左膝（rad） | 初始左脚踝 z（m） | 首步左脚踝 z（m） | 首步基座竖直速度（m/s） |
| --- | ---: | ---: | ---: | ---: | ---: |
| 默认 qpos0 | 1.10 | 0 | 0.125800000 | 0.125790190 | −0.00981 |
| home | 0.98 | 0.8 | 0.068951205 | 0.068941395 | −0.00981 |

以 MuJoCo C 为参考，三后端的默认初态和 home 初态在公共 Q/V 上逐值一致。home 首步的最大 Q 分量误差为 1.20 × 10⁻⁸，最大 V 分量误差为 1.80 × 10⁻⁹，骨盆与双脚踝平移最大误差为 6.99 × 10⁻⁸ m、旋转矩阵最大分量误差为 2.99 × 10⁻⁸。

`keyframe` 接受保存的名字和从 0 开始的序号，匿名 key 可按序号选取。公共导入按源关节顺序解释 qpos/qvel，通过关节名映射到公共布局，将 WXYZ 旋转转为 XYZW。未写满的 qpos 后缀采用模型初态，qvel 后缀采用默认速度，与 4.1.0 的前缀规则对照。选中关键帧时，PHYMEO 按源执行器顺序读取 `ctrl`，按有状态执行器的激活槽读取 `act`，按 mocap 刚体读取 `mpos` 和 WXYZ 格式的 `mquat`。编译器将这些值映射至各实例的后端槽位，并将 mocap 位姿变换到场景坐标。每个世界使用一个仿真时钟，同一世界多个资产显式声明的起始时刻须一致。

默认启动采用 qpos0、零时刻和模型默认输入。指定 `builder.add_mjcf(path, keyframe="running")` 后，首次构造和 `solver.reset()` 都恢复所选关键帧。`solver.reset(worlds=[0])` 只恢复世界 0，其余世界保留已推进的时间、关节和执行器状态。传给 `step` 的控制可以覆盖初始电机命令。三个后端的时钟均为 FP32；若给定步长无法使该时钟前进，会在求解前拒步。

带传动比 2 的滑动电机和一阶滤波执行器有独立的 MuJoCo C 4.1.0 参考。该例从 1.25 s 开始，原始 `ctrl=[6.5,0.8]`，滤波初值为 0.3。滑动电机限幅到 5，首步输出 10 N；推进 1 ms 后激活值为 0.3125。另一个关键帧覆盖负时间、部分控制输入和未填满的 mocap 向量。完整的 mocap 旋转要求非零四元数。

[含完整关键帧的 MJCF](../../tests/reference_newton/robot/keyframe_inputs.xml) · [MuJoCo C 参考生成器](../../tests/reference_newton/robot/keyframe_inputs_reference.py) · [三后端首步与 reset 回归](../../tests/sim_v1/test_mjcf_keyframe_inputs.py)

[三后端与边界回归](../../tests/sim_v1/test_mjcf_keyframes.py) · [独立参考生成器](../../tests/reference_newton/robot/h1_keyframe_reference.py) · [完整 q、v、骨盆与双脚踝位姿](../../tests/reference_newton/robot/h1_keyframe_reference.json)

### H1 的公共电机通道

公共通道按编译后的电机顺序排列，每行都用 MuJoCo C 4.1.0 独立编译同一原文件核对。在 H1 中电机和目标关节同名，传动比均为 +1。表中的上限来自 MJCF 的双侧 `ctrlrange`，每侧绝对值相等。自由基座占前 7 个位置分量和前 6 个速度分量。

| 控制列 | 电机及目标关节 | Q 索引 | V 索引 | 双侧力矩限幅（N·m） | 关节角范围（rad） |
| ---: | --- | ---: | ---: | ---: | --- |
| 0 | `left_hip_yaw_joint` | 7 | 6 | ±200 | [-0.43, 0.43] |
| 1 | `left_hip_roll_joint` | 8 | 7 | ±200 | [-0.43, 0.43] |
| 2 | `left_hip_pitch_joint` | 9 | 8 | ±200 | [-3.14, 2.53] |
| 3 | `left_knee_joint` | 10 | 9 | ±300 | [-0.26, 2.05] |
| 4 | `left_ankle_joint` | 11 | 10 | ±40 | [-0.87, 0.52] |
| 5 | `right_hip_yaw_joint` | 12 | 11 | ±200 | [-0.43, 0.43] |
| 6 | `right_hip_roll_joint` | 13 | 12 | ±200 | [-0.43, 0.43] |
| 7 | `right_hip_pitch_joint` | 14 | 13 | ±200 | [-3.14, 2.53] |
| 8 | `right_knee_joint` | 15 | 14 | ±300 | [-0.26, 2.05] |
| 9 | `right_ankle_joint` | 16 | 15 | ±40 | [-0.87, 0.52] |
| 10 | `torso_joint` | 17 | 16 | ±200 | [-2.35, 2.35] |
| 11 | `left_shoulder_pitch_joint` | 18 | 17 | ±40 | [-2.87, 2.87] |
| 12 | `left_shoulder_roll_joint` | 19 | 18 | ±40 | [-0.34, 3.11] |
| 13 | `left_shoulder_yaw_joint` | 20 | 19 | ±18 | [-1.3, 4.45] |
| 14 | `left_elbow_joint` | 21 | 20 | ±18 | [-1.25, 2.61] |
| 15 | `right_shoulder_pitch_joint` | 22 | 21 | ±40 | [-2.87, 2.87] |
| 16 | `right_shoulder_roll_joint` | 23 | 22 | ±40 | [-3.11, 0.34] |
| 17 | `right_shoulder_yaw_joint` | 24 | 23 | ±18 | [-4.45, 1.3] |
| 18 | `right_elbow_joint` | 25 | 24 | ±18 | [-1.25, 2.61] |

公共模型从编译产物的 actuator transmission 读取目标关节、控制列和传动比。此前公共布局只枚举了 `scalar_controls`，而这 19 个电机发布在 `imported_actuators`。现在 `control.set_joint_targets(h1, feedforward=...)` 按 drive 顺序接收关节侧力矩。步进时由传动比换算并写入后端 `ctrl`，提交后按 DOF 从 `qfrc_actuator` 读回实际驱动力矩。`set_external_joint_effort` 可独立叠加外部广义力。本映射覆盖有界、单电机驱动单标量关节的直接传动。肌腱、多个电机共用一个关节、带激活动力学的执行器仍需独立的控制语义。

单次下发可以直接使用公共控制接口。下例中 `path` 指向原版 `unitree_h1/mjcf/h1.xml`。

```python
from phymeo import sim

builder = sim.ModelBuilder()
h1 = builder.add_mjcf(path, name="h1")
model = builder.finalize(device="cuda:0")
drives = model.joint_descriptions()["h1"].drive_names
command = [0.0] * len(drives)
command[drives.index("left_knee_joint")] = 2.0
control = model.control()
control.set_joint_targets(h1, feedforward=command)

with sim.solvers.SolverPhyCore(model, use_mujoco_tyx=True) as solver:
    a, out = model.state(), model.state()
    receipt = solver.step(a, out, control, dt=0.001)
    assert receipt.status == sim.StepStatus.ACCEPTED, receipt.reason
    knee = model.lookup(h1, "joint", "left_knee_joint")
    torque = solver.observe_joint_effort(out, knee).drive
```

原文件默认姿态下，连续三步只命令左膝，每步 1 ms。表中是 MuJoCo C 4.1.0 独立进程的参考值。每步在 `mj_step` 后读取力矩，并用 `mj_forward` 刷新已积分状态的脚踝变换。三个 PHYMEO 后端分别检查全部 26 个 Q、25 个 V、全部关节驱动力矩、左脚踝世界平移和旋转。

| 时刻（ms） | 命令（N·m） | 实际力矩（N·m） | 左膝角（rad） | 左膝角速度（rad/s） | 左脚踝世界坐标（m） |
| ---: | ---: | ---: | ---: | ---: | --- |
| 1 | +2 | +2 | 1.3489932e-05 | 0.013489932 | (0.03946602, 0.20285999, 0.12579019) |
| 2 | +320 | +300 | 0.00205036969 | 2.036879758 | (0.03916661, 0.20285776, 0.12577084) |
| 3 | -320 | -300 | 0.002048495039 | -0.001874651048 | (0.03916641, 0.20285780, 0.12574143) |

| 实际执行后端 | 三步左膝力矩（N·m） | 最大 Q 分量绝对误差 | 最大 V 分量绝对误差 | 脚踝坐标最大分量误差（m） |
| --- | --- | ---: | ---: | ---: |
| mujoco_tyx CPU LLVM | +2、+300、−300 | 1.14 × 10⁻⁷ | 9.03 × 10⁻⁷ | 8.87 × 10⁻⁸ |
| mujoco_tyx CUDA | +2、+300、−300 | 1.14 × 10⁻⁷ | 6.20 × 10⁻⁷ | 8.87 × 10⁻⁸ |
| 原生 PhyCore CUDA | +2、+300、−300 | 1.14 × 10⁻⁷ | 4.97 × 10⁻⁷ | 8.87 × 10⁻⁸ |

两个 CUDA 求解器共用一次 finalize 的同一个模型。上述三步之后再向全部 19 列同时下发不同的力矩，逐自由度核对实际输出和通道顺序。脚踝旋转矩阵按元素以绝对误差 3 × 10⁻⁷ 验收。

[三后端驱动回归](../../tests/sim_v1/test_mjcf_joint_motors.py) · [MuJoCo C 参考生成器](../../tests/reference_newton/robot/h1_motor_reference.py) · [全部参考数据](../../tests/reference_newton/robot/h1_motor_reference.json)

## 原始文件暴露的缺口

两关节机械臂还有一项数值边界。相同接地姿态在公共 CPU LLVM 接口显式设置 `solver_options={"solver": "cg"}` 后读出 8.140606 N，比 MuJoCo C 4.1.0 的 CG 结果高 1.955 N（31.6%）。显式选择 `newton` 则得到 6.185908 N。上表的通过项采用公共 Python 默认配置。P2PE 的 CPU 默认配置和这个显式 CG 工况应独立验收。

批量加载还暴露了进程级影响。在同一 Python 进程中，tabletop 的 LLVM 首步编译失败后，接着创建的 Panda 和三格式机械臂也报相同的 primitive_narrowphase 编译错误。这些机械臂在新进程能正常推进。逐文件审计因此为每个资产启动独立进程；失败后在长期运行的宿主中继续仿真，仍是单独的恢复能力缺口。

| 输入 | 停止阶段 | 当前证据 | 影响 |
| --- | --- | --- | --- |
| joint_interval_arm.xml | 公共模型可冻结，绑定 SolverPhyCore 时停止 | 几何 pointer 的 capsule 使用 fromto，后端模型准备拒绝该字段 | 要用两个端点生成中心、朝向和长度，并用碰撞位置验收 |
| Newton 1.2.0 原版 tabletop.xml | 三条路径都发布 18 个具名自由关节（126Q、108V），首步结果按后端分化 | 原生 CUDA 首个球的竖直速度为 −0.02418357 m/s，MuJoCo C 4.1.0 为 −0.02418355 m/s。TYX CUDA 在首步报告 TILE_SIZE 静态表达式错误，CPU LLVM 在 primitive_narrowphase 的移位表达式处报错 | 接触内核失败时回执为 UNKNOWN，原初态不能作为成功步进结果。简化的两自由体场景三后端均通过 |
| P2PE 仓内 FANUC R-2000iC/165F URDF 和 STL | 三后端均到达 1 ms 并读回 6 轴状态，数值一致性待定 | 零外加力下，第 6 轴角速度依次为 LLVM +0.09108、TYX CUDA +0.12092、原生 CUDA +0.21250 rad/s。MuJoCo C 4.1.0 直接导入同一 URDF 时拒绝 link_6 的惯量三角不等式 | 首步可执行；资产惯量处理和接触等因素需分别核对，现阶段不能据此承诺三个后端等价 |
| Newton 1.2.0 原版 cartpole.usda | 公共 USD 导入 | articulation 上的 physxArticulation:enabledSelfCollisions 被拒绝 | 真实 USD 模型的扩展不限于场景全局设置，自碰撞过滤也需要单独验收 |
| 更广的 MJCF 样本 | 多数在公共导入停止 | 仓内 mujoco_tyx/test_data 的 46 份 XML 和 Newton 1.2.0 示例中的 XML、USDA 共 56 份。更新后的首个阻塞包括匿名 body、visual、option 的 iterations/ls_iterations 和 flag。另有 extension、statistic 和缺失的 torus OBJ | 这是多特征原文件的首个阻塞。单凭首个诊断无法判断后面的肌腱、执行器、柔性体或碰撞算法能否正确计算 |

原始附件与行业模型未复制进仓库。poser、H1 和 UR10 三个输入主文件的 SHA-256 前 16 位分别为 `8332bbf9537369f0`、`b608eabdc0607c43` 和 `470e6d84248b99cb`。外部模型需保留包内目录和网格。当前矩阵覆盖首步及指定工况；长时稳定性、原始凸网格 EPA 的冻结姿态、多世界异构拓扑、全部执行器/传感器和 USD 扩展仍需各自的物理验收。

与上一轮同一批 64 份原文件逐一核对 SHA-256。先前有 14 份 MJCF 在多体路径首先被 key 的字段校验拦住。现在 3 份（`jdotv/connect_2d.xml`、`connect_3d.xml`、`weld_3d.xml`）均可在三个后端从默认初态推进 1 ms；其余 11 份的首个阻塞已移到下一项，包括匿名 body（5）、求解器迭代等 option 属性（4）、visual（1）和 option/flag（1）。所以清除了 14 个 key 字段阻塞，按整份资产计算净新增 3 份。原版 tabletop 的两个 TYX 首步失败仍单独跟踪。

### 当前阻塞与修复顺序

- **MJCF 匿名对象优先。** 45 份导入失败中，16 份首先遇到匿名 body。为判断修复范围，在这 16 份的临时副本上只补 body 名称，仍有 10 份因匿名 joint、3 份因匿名 actuator、2 份因匿名 tendon、1 份因腱的执行器力范围属性停止。再给四类匿名对象均补唯一名称，6 份能生成 CPU 多体模板，另 10 份暴露空间腱参考构型（8）、滑块曲柄参数（1）和腱执行器力范围（1）。副本只用于定位下一层阻塞，矩阵只计原文件。建议由公共导入器按声明顺序生成确定性标识，避开同类显式名称，验证关节、腱、执行器引用与编译槽位映射。
- 其余 MJCF 首个阻塞为 visual（9）、option 属性或 flag（6）、extension（3）、statistic（2），以及 custom、subtreelinvel、几何 margin、tactile、缺失 torus.obj、include、hfield、size、light 各 1。visual 的显示元数据和 option 中影响求解的参数应分别验收。
- USD 的 7 份导入阻塞为刚体缩放（2）、关节系统自碰撞开关（2）、初始角速度（1）、外部组合（1）、场景 broadphaseType（1）。URDF 的 4 份均通过读回，FANUC 仍需独立物理参照。
- tabletop 是唯一在导入后分化的资产。原生 CUDA 已能读回，两个 TYX 后端均在首步失败。该问题适合独立做接触内核回归，修复后可直接对照同一原文件的原生结果。

## 复跑

在有 TYX、OpenUSD 和 CUDA 的环境中，从本分支的可编辑安装运行，或将 `PYTHONPATH` 指向当前检出的 `src`。将 `PHYMEO_PHYCORE_SOURCES` 指向与 GPU 匹配的 codedev Host 和六个 CUBIN 的清单，`PHYMEO_POSER_URDF` 指向原附件，`PHYMEO_NEWTON_ASSET_CACHE` 指向含上述两个版本资产包的目录。后两项只影响外部文件测试。本机验证的 schema 4 原生 Host 为 `mw_phycore_native_host.pyd`，SHA-256 前 16 位为 `6508e90aaa6bcc48`。手动触发的 GPU 集成工作流已加入随库三后端矩阵和 1,024 世界测试。

```sh
python -m pytest -q -rs --require-phycore-cuda tests/sim_v1/test_multibody_compatibility.py tests/sim_v1/test_mjcf_joint_motors.py tests/sim_v1/test_mjcf_keyframes.py tests/sim_v1/test_mjcf_keyframe_inputs.py tests/sim_v1/test_replicated_phycore.py
python scripts/audit_multibody_assets.py --output assets.json src/mujoco_tyx/test_data path/to/tabletop.xml path/to/robot.usda
```

批量审计命令逐文件记录源哈希、失败阶段或三条路径的实际后端、时间、关节位置、速度及全部具名刚体的世界位姿矩阵。文件全部合格时退出码为 0，有缺口时为 1。审计使用默认场景与零命令；输出可用于挑选下一批需要独立物理参考的资产。数值正确性由上面的带断言回归覆盖。

本轮导入器、跨后端兼容性、USD 及 1,024 世界组合回归 129 项全部通过。最终两份原始资产的数值断言和两项 1,024 世界回归再次通过，另有两项非法 MJCF 观察声明的拒绝测试通过。

上一轮基线（2e26f5ce）的本地专项共 74 项通过，其中包含 5 项已知拒绝的诊断断言、2 项 1,024 世界回归及 1 项原生载荷绑定验证。原有 sim_v1 回归在默认测试模式下 796 项通过，42 项因专用运行模式或清单条件跳过。模型装配与资源相关回归 374 项通过。粒子 XPBD 在 CPU LLVM 和 CUDA 上分别通过 22 项。
