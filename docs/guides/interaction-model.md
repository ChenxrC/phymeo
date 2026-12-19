# 冻结 Model 的同世界原生相互作用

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
