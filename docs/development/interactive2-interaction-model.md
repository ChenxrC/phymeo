# H09：冻结 Model 的同世界原生相互作用

公开入口为 `phymeo.sim.interaction.SolverInteractionModel`。它消费通用
`sim.ModelBuilder` 已冻结的 URDF / 浮根 URDF / `RigidBody`，没有第二份手写
动力学声明。每个选中逻辑世界的所有实例组成一个完整原生模型，使用一个
`MuJoCoRuntime`。多世界 Model 必须显式传 `world=`；其余世界不属于该运行
实例，不能把此接口称为多世界统一调度。

```python
from phymeo.sim.interaction import SolverInteractionModel, MuJoCoWorldProfile

profile = MuJoCoWorldProfile(
    timestep=1/1024, friction=(0, 0, 0), joint_limits=False, contact_dim=1,
)
with SolverInteractionModel(
    model, profile=profile, contacts="cross-instance", mode="cpu", world=17,
) as solver:
    result = solver.advance(model.control())
    frame = solver.observe()
```

`mode` 必须显式是 `cpu`、`interpret` 或 `cuda`。CPU 执行原生 FP64；
后两项执行既有 MuJoCo-TYX FP32，下载值由 FP64 数组承载。没有后端回退。
TYX 的发布来自 `integration_snapshot`，不会调用 CPU endpoint forward 来
冒充设备接触或设备步进；物理载荷取 `frame.native.last_step` 的原始回执。
CPU `frame.native` 另含 endpoint forward 观测，不能混用两个相位。

`InteractionFrame` 明确保留原生 qpos/qvel：四元数 WXYZ、自由根原点线速度和
本体角速度。它不是通用 `sim.State` 的 XYZW / 世界 COM 速度布局。根初态按已有
`compile_mujoco_world` 的转换映射；通用刚体按同一 COM→原点公式转换。
帧带 runtime/world/generation/epoch/tick、原 Model ID 与完整原生 source SHA。
控制仍由同一 Model 的 D 切片、kp/kd、冻结额定 cap 进入原生 affine PD。步内
改变 cap 明确拒绝。未知提交保留最后确认帧并要求重建整个所选世界。

## 支持边界

| 组合 | CPU | TYX interpret / CUDA |
|---|---|---|
| 普通/折叠固定标量树；D 子集/重排/零驱动 | 普通双滑块正控通过；其他映射本批未逐项实测 | 普通双滑块正控两模式通过；其他仍按原生资格 |
| 普通浮根树 + 内部驱动反作用 | 2 kg根+1 kg滑块正控通过 | interpret/CUDA均通过；产品步内禁止 CPU mj_step |
| 同世界两 URDF + 可运动箱 + 接触 | 零摩擦normal正控通过，一个完整 owner | interpret/CUDA均通过，含载荷/几何/力矩 |
| 球从离地到真实地面接触 | normal正控通过 | interpret/CUDA均通过 |
| 两标量树关节 + 点闭链 + 载荷 | 保留原生 equality，128步正控通过 | 两模式均明确拒绝 equality；仅是限制证据 |
| 任意 affine/mimic、折叠浮根、柔性体 | 前拒 | 前拒 |
| 同实例自接触、超过 30 个 collider | 前拒/不声明 | 相同限制 |
| 已登记 HOST penalty pair / restitution | 前拒，不能丢弃或暗换模型 | 相同限制 |

`MuJoCoWorldProfile` 是显式选择的另一个物理法则：原生软接触、原生摩擦和可选
软 joint limits。它不是 HOST 刚度/阻尼参数的转换。通用形状的 collision 几何、
显式/形状积分质量、COM 与完整惯量保留；visual 不变成 collider。刚体只支持
box/sphere/局部 +Z plane，shape 可带位姿。非零 restitution 未实现，前拒。
profile 的 friction 用于原生接触，但刚体 collision 的 authored sliding friction 必须
与 profile[0] 精确一致（包括零）；不一致在任何冷原生编译之前拒绝。相等值明确
保留并映射，绝不丢弃非默认材料。torsional/rolling 是 profile 的显式额外参数。

跨实例接触以每 geom 独立 bit 编译源 group/mask 的双向许可关系，保留 sphere、
capsule、无圆角凸 hull、cylinder/ellipsoid 的既有编译能力；不删除几何，不通过
跨世界接触代理施力。无 `npair` 表，避免为 TYX 引入其尚未移植的 explicit-pair
语义。此处的 30 geom 限制是明确的位图编译边界，不是物理算法容量承诺。
同实例 self-contact 不包含在 cross-instance 模式中。

`PointClosure(InteractionPoint(handle, link, local_point), ...)` 使用实例限定
源 frame，可跨同世界两个实例，也可闭合一个树。固定折叠 frame 复用原始 frame
到物理 body 的变换。原生 connect 的两个 site 被约束到同一点；不通过修改
关节初态来假装闭合。[MuJoCo connect 语义](https://mujoco.readthedocs.io/en/3.3.4/XMLreference.html#equality-connect)

## 事前验收矩阵（2026-12-08，执行前固定）

这些是此次有限试件门槛；原 HTML 只规定组合/真实耦合能力，未给普适数值界限。
不根据首次实测调整。公共源来自真实 URDF 与通用刚体构建，所有轨迹 `h=1/1024 s`。

| 子项 | 冻结输入 | 判据 |
|---|---|---|
| A 浮根反作用 | 零重力；2 kg 根 + 1 kg X 滑块；内部电机 +1 N；64 步 | CPU root a=-0.5、relative a=1.5 m/s²；半隐式解析 q/v 各误差≤1e-10；COM位移与总动量≤1e-10 SI，根反向/关节正向 |
| B 受载闭链 | 两正交标量滑动关节；末端与固定参考点 connect；+1 N；128 步 | 独立 endpoint site距离≤5e-4 m；neq=1、约束行≥3、非零约束反力；不能删 equality |
| C 双 URDF + 箱 | 两个1 kg滑块球半径0.05 m；1 kg、边长0.2 m箱；两侧初压入0.001 m；y偏置+0.02/-0.015 m产生非零力矩；驱动+0.5/-0.25 N；128步 | 两个机器人—箱 pair均出现；箱x位移>1e-5 m；真实非零角约束力>1e-6；逐接触共同点力/力矩经独立Jacobian投影的合力与原生 generalized constraint相差≤1e-10 SI |
| D 地面过渡 | 球半径0.05 m、起始z=0.06 m、重力-9.81 m/s²；128步 | 首步无载荷，后续必须出现正法向真实接触力；原生顺应穿透<0.01 m，不称硬不穿透 |
| E 发布/失败 | 跨Model、错world、跨world闭合、NaN控制；真实mj_step后未提交候选损坏；完整提交后抛错 | 前拒不推进；已确认候选拒绝保留帧；不确定提交不推定零，完整reset后generation+1 |

CPU A/B/C/D 独立 `MjData` 从同源 MJB 与相同初态/控制推进，整窗 native q≤1e-12、
v≤1e-11。A 另有解析质量/动量基准；B 另用独立几何闭合；C 另用接触Jacobian。
这些分开防止“同调用等于同调用”的空验收。

TYX A/C/D 整窗 native Q≤1e-4、V≤1e-3，沿用
`tests/mj_compat/test_mujoco_tyx_forest.py` 的既有连续轨迹预算；不把 FP32 结果放进
CPU FP64 精确门。TYX B 保留 equality 后明确原始 capability error，不算物理通过。
C 的短离面负控将两机器人移至 x=±0.4，首步无接触。

## 执行状态

首版登记时尚未执行；后续父进程实测见下节，原登记命令保留。测试与数值仅由
父进程串行运行，本文不把能力准入或文本审阅当作通过结果。不改旧 HOST / H07 接口。

```powershell
python -m pytest tests/sim_v1/test_interaction_model.py -m "not tyx" -q -s
python -m pytest tests/sim_v1/test_interaction_model.py --tyx-mode=interpret --require-tyx -q -s
python -m pytest tests/sim_v1/test_interaction_model.py --tyx-mode=cuda --require-tyx -q -s
```

文件拆分：`_interaction_model.py` 只作冷转换/身份及控制映射；
`_interaction_model_runtime.py` 只协调既有原生事务与发布；
`sim/interaction.py` 为独立公开入口。没有新建积分器、接触求解器或复制动力学。


## 父进程实测记录与最终范围

以下日志位于 `artifacts/interactive2-final-three-20261208/`，由父进程串行执行；
实现作者未自行运行项目。保留原失败，不把前置环境错误或 capability 拒绝算作
物理通过。

| 日志 | 结果 | 解释 |
|---|---|---|
| `interaction-host-01.log` | 1 passed，8 deselected，5 errors，2.30 s | 地面 CPU 已通过；其余5项在 pytest 临时目录 ACL 处失败，尚未进入试件 |
| `interaction-host-02.log` | 5 passed，9 deselected，2.29 s | 使用可写临时目录专门补验5项；与上轮合计覆盖原6个 CPU 用例 |
| `interaction-cuda-01.log` | 2 passed，2 failed，10 deselected，7.11 s | 浮根实际执行与闭链明确前拒通过；地面/双臂的测试误读了 TYX 没有的 `constraint_address` |
| `interaction-cuda-02.log` | 2 passed，12 deselected，2.73 s | 按真实 `active` schema 修复后，地面和双臂载荷/几何/力矩检查通过；CUDA合计覆盖4项，其中3项是物理正控 |
| `interaction-interpret-01.log` | 4 passed，10 deselected，53.09 s | 同样3个物理正控及1个 equality 能力拒绝 |

CPU 浮根解析反作用、载荷闭链、双 URDF+运动箱、地面过渡与两项入口/失败合同
均通过原门。interpret/CUDA 均真实执行浮根、地面、双臂+箱；**设备 equality
仍不支持**，对应测试通过表示正确拒绝，不能记为设备闭链物理通过。本组日志
未单独输出通过用例的误差最大值，本文不从“通过”反推具体误差数字。

异构接触记录始终保留原始类型：CPU `MuJoCoContact.constraint_address`，
TYX `MuJoCoTyxContact.active` / `MuJoCoTyxNormalContact.active`。测试显式识别
三类，不补造约束地址。设备接触还使用其真实 force / COM wrench 与同入步点、
COM 重建验证。两侧力及按原生 FP32 lever 减法规范重建的力矩核1e-10；独立
CPU 入步几何/Jacobian/广义力对照沿用
`tests/mj_compat/test_mujoco_tyx_normal_contacts.py::_assert_receipt` 的已有原生精度合同：
geometry rtol3e-5/atol4e-5，wrench2e-5，J rtol2e-4/atol5e-5，
广义 constraint rtol3e-5/atol3e-5。该独立诊断在产品设备推进之外执行。
原 CPU 精确门、设备整窗 Q/V 门和所有物理输入均未修改。

最终验收覆盖原物理试件及以下材料、身份边界。完整 `test_interaction_model.py` 在同一进程运行 CPU、TYX 解释及真实 CUDA，30 项全部通过，耗时 24.46 s。逐项结果见 `interaction-all-final.xml`。

- 当前材料 schema 无 unset 标记；刚体 collision 的 authored friction（包括零）
  必须精确等于 profile 的 sliding friction。任何不一致或非零 restitution
  在所选世界任何冷原生编译之前拒绝。匹配的非零滑动摩擦写入原生 geom；
  profile 的 torsional/rolling 系数仍是显式选择的额外参数。
- 16个新 CPU 回归覆盖材料不匹配/匹配保真、runtime/world/generation/epoch/tick、
  四控制字段非有限值与错世界、损坏原生 world/tick/精度/坐标及非布尔发布 mask。
  原生读取明确检查 FP64 承载、有限性和完整维度；损坏回读不签发新 committed stamp。
- 非零摩擦目前增加的是编译保真回归；本文不据此声称非零摩擦耦合的所有
  物理组合已实测。此次物理接触正控为 condim1、零摩擦。

本次交付是 H09 的明确受限矩阵：不声称任意浮根/闭链/摩擦/自接触组合、
折叠浮根、affine/mimic、柔性体、多世界统一调度或其他设备平台全部完成。
