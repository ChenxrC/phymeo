# PR05 程序化刚体、质量与接触

`phymeo.sim` 可以登记程序化刚体，在冻结模型中保存碰撞对，并通过 `RigidHostSolver` 推进有界的 HOST 场景。质量与接触并未换成示例公式求解器：自由预测调用现有 `RigidSemiImplicitSolver`，检测调用现有 `CollisionWorkspace`，响应调用现有 `RigidPointPort`、`ParticlePointPort`、`MultiDomainPointOperator` 和 `solve_contact_impulses`。

## 创建和推进

```python
from phymeo import sim

b = sim.ModelBuilder(world_key=17, gravity=(0, 0, -9.81))
ball = b.add_body(
    sim.RigidBody((sim.Shape("ball", sim.Sphere(0.1)),), sim.ShapeMass(1000)),
    name="ball", base_position=(0, 0, 0.101), linear_velocity=(0, 0, -1),
)
ground = b.add_body(
    sim.RigidBody((sim.Shape("ground", sim.Plane(), mass=False),), fixed=True),
    name="ground",
)
b.add_pair(b.lookup(ball, "collider", "ball"),
           b.lookup(ground, "collider", "ground"), mode="external")
model = b.finalize()
a, out, control = model.state(), model.state(), model.control()
with sim.RigidHostSolver(model, contact_capacity=4) as solver:
    contacts = solver.detect_contacts(a, control, 0.01)
    receipt = solver.step(a, out, control, 0.01, contacts=contacts)
    if receipt.accepted == (True,):
        a, out = out, a
    observed = solver.observe()
```

`internal` 在本步内部检测；`external` 要求调用者先取得本 owner 的接触包，再显式交给本步；`none` 和 `excluded=True` 不检测、不响应。所有 pair 来自 `ModelBuilder.add_pair`，不能在求解器构造时另传一套配置。声明中的端点含世界、实例、原 collider 名称及局部序号，反向重复 pair、跨 builder、同实例和跨世界端点均拒绝。未声明 pair 不会自动产生接触。

## 质量、坐标与角色

- `Box.size` 是完整边长，`Sphere.radius` 是半径，单位为米。形状局部位姿相对作者定义的 body 原点；四元数为 xyzw。
- `Shape.visual`、`Shape.collision`、`Shape.mass` 独立。显示副本须显式 `mass=False`，不会因为同时登记为碰撞与显示而重复计算质量。
- `ExplicitMass(mass, com, inertia_com)` 的质心和完整对称惯量张量均在 body 坐标系，惯量参考点为质心。要求有限正质量、正定惯量及物理主惯量三角不等式。
- `ShapeMass(density)` 仅对 `mass=True` 的实心球/盒积分，旋转局部惯量，再按平行轴定理移到共同质心。这是可加的实体质量，不是布尔并集；重叠质量体会相加。无限平面不能贡献有限质量。
- 动态实例 Q=7，依次为世界中的 body 原点位置与 xyzw；V=6，为世界质心线速度和世界角速度；D=0。非对角惯量通过主轴变换交给现有刚体引擎，输出再还原到作者 body 坐标。固定实例 Q/V/D 均为零，位姿保存在固定放置中。
- `contact_effort` 按 V 顺序保存真实冲量除以本步时长；转动项为质心处力矩。`drive_effort` 为零。位置稳定化单独记录，不能把修正位移当作速度或接触冲量。

## 当前执行能力

本 owner 支持单世界、CPU FP64、最多 64 个程序化刚体与最多 128 条接触。自由运动可使用所声明的有效球/盒质量；实际接触限于质心球与固定世界 +Z 水平半空间，每个动态刚体至多一个启用的平面 pair。检测为离散步末检测，没有 CCD。

当前响应材质为 `ContactMaterial(friction=0, restitution=0)`。非零摩擦、非零恢复系数、盒接触、倾斜面、多个支撑约束及 articulated/rigid 混合 owner 都在绑定时明确拒绝。声明可以保存更一般的质量或材质数据，但这不授予某个求解器执行能力；没有以独立推进再拼接结果冒充同世界耦合。V24 的跨机器人/刚体真实耦合仍须后续单独接通。

## 外部接触和发布

接触包当前只接受 `detect_contacts` 从同一活 owner 发出的完整预测查询结果，不接受任意第三方制造的接触表。它绑定 model、runtime、world、generation、epoch、tick、时间、输入 q/v、Control、dt 和容量。复制字段不复制提交资格；新查询替换旧未消费包，成功提交消费包，reset 令旧包失效。

外部包中的真实法向、接触点及稳定化质心直接进入旧冲量图。外部步不会丢弃这份数据后重新检测该 pair。容量、过期、跨 owner、重复提交等失败都发生在响应前；不会发布部分接触或新状态。`observe()` 总是最后确认帧。拒步收据的 `rigid_contacts` 为空，不复用上一成功步的接触证据。

## 已运行的针对性验证

2026-12-07，在当前 Windows HOST 源码执行的 26 项刚体专测通过；公共 builder 外部接触对照也通过。专测文件为 `tests/sim_v1/test_rigid_mass.py`、`test_rigid_contacts.py`、`test_rigid_free.py`。

V14 验证 0.2 m、1 kg 立方体主惯量 `1/150 kg·m²`，偏心组合、旋转非对角惯量、显式数据独立所有权及显示副本不重复计重。偏心自由运动直接对照既有自由刚体引擎的质心与转动状态。V15 的球面响应直接对照现有 Y-up `RigidSpherePlaneSolver`，显式映射到本接口 Z-up，并验证排除对零响应和不支持能力前置拒绝。V16 验证内部/外部相同物理输入的 q/v/冲量逐字一致、外部无重复检测、双方力平衡、容量/错帧/跨 owner/重复/reset 拒绝及确认帧保留。

以上是 HOST 有界刚体路径证据，不是 GPU、通用摩擦、多接触或跨机器人耦合验收。
