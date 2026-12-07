# 从冻结场景查询碰撞

在 builder 上用 `add_pair(..., mode="external")` 登记需要公共查询的配对。HOST 入口接收冻结的刚体 Model，可查询球、盒和固定平面。它取用 State 中每个实例的姿态，复合形状的局部位姿也参与变换。多个世界使用同一个 CompactWorldContactWorkspace，各自报告容量和证据。

```python
from phymeo import sim

with sim.CollisionPipeline(model, limits=sim.ContactBufferLimits(contacts=64)) as pipe:
    out = pipe.contacts()
    report = pipe.collide(a, out)
    if out.valid:
        for pair in out.rows:
            print(pair.first, pair.second, pair.status, pair.witness)
```

当前帧的离散查询在单一时刻取样。显式扫掠使用 `CollisionPipeline(model, mode="sweep")`，调用 `pipe.collide(a, out, motion=sim.TranslationSweep(duration_s, displacements))`。位移为世界坐标的米数，字典完整覆盖 `pipe.keys`，固定物体须显式给零。管线从当前帧计算起点。结果保留首碰的归一化时间包围区间，可用 `report.intervals` 换算成仿真时刻。此版本支持显式平移，具体形状配对以底层检测证据为准。遇到未解析的特征，返回 `unresolved` 和原始诊断。

物理预测有独立入口。它在同一个刚体求解器的自由运动候选上取样，使用其校验过的法向、接触点和稳定位置。

```python
with sim.RigidHostSolver(model) as solver, sim.CollisionPipeline(model) as pipe:
    out = pipe.contacts()
    report = pipe.predict(a, out, solver=solver, control=control, dt=h)
    if out.valid:
        receipt = solver.step(a, b, control, dt=h, contacts=out)
```

这条响应路径支持球心在质心的自由球与固定水平平面，使用零摩擦、零恢复系数。预测包绑定求解实例、世界、generation、epoch、tick、时间区间及状态和控制输入，只能使用一次。结果状态为 `capacity_exceeded` 时，通过 `required_contacts` 和 `overflow` 可查需求。候选容量先耗尽时，接触数仍未知。调用失败会使传入的输出失效；扩大容量后重新查询。离散和扫掠报告可保留作几何观察。力在求解器成功发布后读取。

## H03 / HV03 的有界支持矩阵

H03 的合同是冻结模型、公共查询、版本化证据和已支持响应的一致通路；并未承诺每种几何配对都有刚体动力学响应。以下各列独立解释，几何成功不授予施力权限。

| 配对与运动 | 当前离散几何 | 显式平移扫掠 | `predict` → `RigidHostSolver.step` |
| --- | --- | --- | --- |
| 球 / 固定水平面 | 原引擎球面见证 | 首碰时间包围区间 | 球心位于 COM、μ=0、e=0；支持单球或多个互相独立的球，各球只有一个活动平面配对 |
| 球 / 球 | 原引擎圆形状见证 | 首碰时间包围区间，允许两端均分离 | 明确拒绝 |
| 盒 / 盒 | 完整凸体见证和材料编号/接触片 | 纯平移凸体首碰区间，允许两端均分离 | 明确拒绝 |
| 球 / 盒 | 球到完整凸体的几何见证 | 原引擎支持的纯平移路径 | 明确拒绝 |
| 盒 / 固定平面 | 原静态 plane-hull 支撑见证和接触片 | 非零运动保留 `unsupported: plane_hull_motion_or_rounding`，公共状态为 `unresolved`；不降级为离散 | 明确拒绝 |

球/盒局部形状位姿与当前 body 姿态用于几何变换；平面必须固定。几何可使用多个世界，结果按 Model 的世界槽顺序返回，世界键不会被当作连续槽号。上述响应 owner 仍限单世界。显式扫掠只接收 `TranslationSweep`，不将速度、旋转请求或缺失路径猜作平移。所有 collider 必须提供位移；同一 body 上的 collider 必须同移，固定 collider 必须零位移。位移在构造时复制为不可变三元组，外部数组的数据、shape 或 dtype 修改都不能改变这次运动声明。`sim.Shape` 当前不登记 capsule、mesh 等其他几何，不能把底层具备的额外形状自动算作本入口支持。

本轮对照没有扩展碰撞动力学或构造近似接触力。`test_h03_collision_equivalence.py` 用独立旧式 `CollisionModel` / `CollisionMotion` 声明，经公开 `CollisionWorkspace`、`detect`、`compact_contacts` 与新公共 Pipeline 比较完整记录；没有调用新 adapter 的私有几何生成器作为 oracle。矩阵覆盖正反注册顺序、非碰撞视觉形状在前的 collider 编号、显式扫掠首碰、两个真实世界、候选/接触/诊断容量及拒绝语义。静态和扫掠查询只产生几何。

全字段对照暴露并修复了 compact 发布遗漏的 `CollisionPair.witness_shapes`：它保存触碰/首碰双方的不可变形状登记，用于后续核验材料坐标、半径和形状，不是可忽略的缓存。full 与 compact 现在调用同一绑定函数。稀疏输出可省略分离配对，但不能剥离保留接触记录的物理来源；没有通过测试跳过字段或关闭完整载荷来掩盖差异。

`test_h03_response_equivalence.py` 使用原 `RigidSpherePlaneSolver` 的真实候选/结果对照新公共 `predict` → `step` → `State.read`。旧 Y-up 与新 Z-up 通过一个行列式为 +1 的基变换对应，保留质量、半径、重力、初态和步长。单球及双独立球逐帧比较位置、速度、原候选到结果的实际动量变化，以及新发布的 `contact_effort * dt`；同时检查双方作用力平衡。位置修正单独报告，不从几何 gap 伪造载荷，不将盒子静态见证算作盒子响应。三帧仅是版本递进的回归设置，不是原 HTML 另行规定的步数门槛。

## 查询、施力与帧版本

`CollisionReport.model_id` 绑定冻结模型实例；每条几何记录的 `CollisionKey(world, body, shape)` 保留实例和 collider 的局部编号。已有物理帧的 `report.stamps` 含 `runtime_id`、外部 `world_key`、`generation`、`epoch`、`tick`。初始未绑定 State 的纯几何查询没有运行实例戳，明确返回空 `stamps`，不能假装它已有求解器身份或载荷。离散 `intervals` 是单一时刻；扫掠是显式运动区间；预测是该 owner 的输入帧至候选终点区间。

`predict` 的戳对应施力的输入帧；成功 receipt/State 的戳对应提交后帧。两者必须保留相同运行实例、世界和 generation，tick/epoch 随一次成功提交递进。内部 witness 只用于已发行预测包，不接受普通 `collide` 的几何报告代替响应输入。新预测使同 owner 旧包失效；错误运行实例、旧输入帧、错误 dt、reset 后旧 generation、外来模型及错工作区均不能应用该包。成功消费后 `Contacts.valid=False`，旧包不能重放。

输出对象每次调用先清除旧成功结果；缺路径、错模型/工作区、过时源帧、异常或容量失败不能显示旧条目冒充本次成功。候选容量不足时接触总数尚未知；接触或诊断容量不足时保留确切所需数和 overflow 分类，禁止截断后当作完整结果。保留的历史 `CollisionReport` 仍只是当时的不可变几何证据，不是下一步授权。

串行验证入口（本次编写不代表已经执行）：

```console
python -m pytest tests/sim_v1/test_h03_collision_equivalence.py tests/sim_v1/test_h03_response_equivalence.py tests/sim_v1/test_scene_collision_pipeline.py tests/sim_v1/test_rigid_contacts.py
```

最终完成状态依据统一执行记录确认；未覆盖任意活动刚体接触、摩擦恢复、旋转扫掠公共封装或盒子响应。
