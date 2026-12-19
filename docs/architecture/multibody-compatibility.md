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
