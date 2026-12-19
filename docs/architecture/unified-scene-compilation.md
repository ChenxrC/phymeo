# 统一场景编译与可选 MuJoCo 路径

## PhyCore integration profile

The PhyCore compiler uses PHYMEO native model inputs. Its dependencies are listed
in `requirements/phycore-compiler.txt` and exclude MuJoCo. The optional MuJoCo
backends are separate solver integrations.
Historical qualification is recorded in [PhyCore runtime](../guides/phycore-runtime.md);
it does not qualify the new upstream/TYX combination.

~~~mermaid
flowchart TD
  A[URDF / MJCF / 程序资产] --> B[Phymeo公共资产与来源校验]
  B --> G[原 SceneDeclaration → compile_scene]
  G --> Old[原受限 HOST / resident 场景]
  B --> P[ParticipantSceneDeclaration → compile_participant_scene]
  P --> R[host_patch / none：多参与者 ResidentSceneBatch]
  R --> RQ[真实设备FK → bounds/BVH / 有限查询]
  R --> RR[既有材料载荷与完整J/M → 原共同发布]
  Node[ParticipantDeformable：稳定节点/面身份与材料] --> P
  P --> D5[deformable_normal：唯一D3共同owner]
  D5 --> Q[同入步节点bank + 运动球/胶囊FK → 查询]
  Q --> Law[合法RESOLVED行 → facet NormalLayer]
  Law --> NC[节点 integrate / ordered elastic / reconstruct]
  NC --> DC[可选D6：一次ordered轴向速度耗散；None/零保持原路径]
  Law --> RC[反向COM wrench → 原刚体候选]
  DC --> Joint[完整候选/phase/反力先验证 → 一次共同发布]
  RC --> Joint

  Source[原MJCF/URDF + includes/assets] --> CPU[CPU MuJoCo编译 → 拥有的MJB/原生映射]
  CPU --> Lower[显式有限asset lowering]
  Lower --> B
  CPU --> Native[原生模型准入 → MuJoCo-TYX动力学/primitive约束]
  Native --> Runtime[MuJoCoRuntime → 专用VecEnv/RSL接口]
  CPU --> CPUrun[显式CPU mj_step：独立路径]
  CPU --> Warp[显式MuJoCo-Warp：独立路径]
  CPU --> Buckets[MuJoCoTyxHeterogeneousBatch：按完整来源分桶]
  Buckets --> Leaves[每桶原MuJoCo-TYX runtime候选]
  Leaves --> Aggregate[全部桶验证后聚合发布；独立world]
~~~

resident刚柔、原生MuJoCo-TYX、异构原生world聚合是三条不同的运行架构。图中没有D3到MuJoCo约束求解器的通用耦合边，也没有任意SceneDeclaration反向导出MjSpec的边。异构聚合不产生跨桶碰撞；CPU/Warp显式路线不作为TYX缺失能力的静默回退。

## 构建与运行的边界

| 层 | 公共入口 | 负责的内容 |
|---|---|---|
| 原生编译前端 | `phymeo.builders.mujoco_compiler.compile_mujoco` / `compile_mujoco_xml` | CPU解析、defaults/include展开、推导惯量；保留完整编译物与来源；显式转换到已有资产 |
| 原场景声明 | `phymeo.builders.scene_compiler.SceneDeclaration` | 每world一个受支持资产及初态/控制/有限静态环境；原语义不变 |
| 多参与者声明 | `ParticipantSceneDeclaration` / `compile_participant_scene` | 显式资产、participant/world、控制、collider和完整材料对表；host_patch/none复用resident共同事务 |
| 刚柔声明 | `ParticipantDeformable` + `contact_response="deformable_normal"` | D5/M-B1静态lowering到唯一D3 owner；每world一个节点模型和多个独立ordinary单body运动球/胶囊，总participants≤8/worlds≤8 |
| 可选材料耗散 | `DeformableNodeWorld(dissipation=DistanceDissipation(...))` | D1直接使用或D5透传；原弹性重构后、候选发布前一次轴向速度pass |
| Phymeo编译 | `scene_capabilities` / `compile_scene` | 在支持域内选择HOST或TYX；保留原物理程序、碰撞身份和控制语义 |
| MuJoCo运行 | `phymeo.backends.mujoco_runtime.MuJoCoRuntime` | 选择原生CPU或独立CUDA路径；同一编译模型的多个独立world |
| 异构原生world | `MuJoCoTyxHeterogeneousBatch` | 完整来源分桶，复用原同构runtime；当前上限8模型16world、相同h |
| 环境与策略 | `ResidentVectorEnv` / `PolicyRunner`及专用`MuJoCoTyxVectorEnv`/RSL适配 | 显式消费相应状态/控制schema；不是所有runtime可以互换接入同一Task |

`interpret` 是 TYX 的 CPU 解释路径，不表示已有通用原生 CPU 编译后端。原Phymeo resident接触路径仍可能包含HOST几何与力律；新的MuJoCo-TYX T4几何、行装配和共同求解在设备内执行。两条路径分别标注，CPU编译、观察与示例策略推理仍存在。

当前 MuJoCo 分支消费原编译记录；不支持任意 `SceneDeclaration` 反向生成 `MjSpec`。这样可以保留原生模型中的 tendon 等功能，同时防止把原生 MuJoCo 能力错误归给 Phymeo/TYX。

## 可选依赖

核心安装仍只依赖 NumPy，导入新公共模块不加载 MuJoCo、Warp 或 TYX。

```text
pip install "phymeo[mujoco]"
pip install "phymeo[mujoco-warp]"
```

原生 CPU使用 MuJoCo 3.3.7；独立CUDA适配限定已验证的 MuJoCo 3.3.7 / MuJoCo-Warp 0.0.2 / Warp 1.17.0 组合。TYX仍按项目原独立安装流程使用，未修改其pin。

## 两类编译方式

以下场景由一个有标量关节的编译资产建立。资产的q/v已经转换到Phymeo公共坐标。

```python
import numpy as np
from phymeo.builders.mujoco_compiler import compile_mujoco
from phymeo.builders.scene_compiler import ArticulationWorld, SceneDeclaration, compile_scene
from phymeo.core.robot import RobotState
from phymeo.runtime.robot_scene import RobotCommand

compiled = compile_mujoco("slider.xml")
count = len(compiled.asset.joint_names)
world = ArticulationWorld(
    4, compiled.asset, RobotState(compiled.initial_q, compiled.initial_v),
    kp=np.zeros(count), kd=np.zeros(count), effort_limit=np.full(count, 5.0),
)
declaration = SceneDeclaration((world,))
with compile_scene(declaration, backend="cuda") as runtime:
    runtime.set_controls({4: RobotCommand(compiled.initial_q, feedforward=np.ones(count))})
    accepted = runtime.step(0.001)
    state = runtime.snapshot()[4]
```

浮根资产使用 `FloatingRobotState` 和 `FloatingRobotCommand(RobotCommand(...))`。静态环境通过 `FiniteStaticShape` 及显式材料加入声明。编译记录的 `unlowered_world_geom_ids` 必须单独处理；`.asset` 本身不是完整环境。

原生编译记录另提供 `collision_source`，保留固定根融合前的 body/geom 身份与编译后
native geom ID。`instance` / `world` 编译参数只限定该来源命名空间，不复制模型或
更改 resident layout。`collision_source.plan_exclusions(...)` 仅校验并生成显式排除
计划；PhyCore 的 native_assembly/native_exclusions 适配显式消费该计划并生成原生输入。
其他求解路径不自动继承此资格；不能把计划生成成功当作接触已被排除。
调用、身份范围和已验证版本见[碰撞规则 C0 合同](../guides/robot-collision-rules.md#9-c0-已实现合同2026-11-11)。

选择原生 MuJoCo 物理时保留原生坐标、控制和接触律：

```python
from phymeo.backends.mujoco_runtime import MuJoCoControl, MuJoCoRuntime
from phymeo.builders.mujoco_compiler import compile_mujoco

compiled = compile_mujoco("scene.xml", require_asset=False)
with MuJoCoRuntime(compiled, world_keys=(4, 19), mode="cuda") as runtime:
    runtime.set_controls({4: MuJoCoControl([1.0]), 19: MuJoCoControl([-1.0])})
    accepted = runtime.step(runtime.timestep)
    states = runtime.snapshot()
```

`mode="cpu"` 使用 `mj_step`；`mode="cuda"` 默认选择新 MuJoCo-TYX，显式 `implementation="warp"` 才使用 MuJoCo-Warp。TYX的CPU解释验证用 `mode="interpret"`。缺少依赖、不支持特性或设备不可用均报错，没有CPU或Warp静默回退。控制长度必须匹配原生actuator数。含多后端选择的示例入口见 `examples/unified_scene.py`。

T1/T2的 `states[world].last_step.dynamics` 提供同次设备入步body pose/COM、世界COM Jacobian、M、bias、passive、applied和smooth acceleration；`integration_acceleration`另保Euler隐式阻尼解。T2的input_q/input_v保原生不同维度，root-origin世界线速度与root-local角速度不改为Phymeo资产坐标。端点CPU观察不能替代这些入步量。

T3a沿用上述动力学，在设备上按“FK→mechanics→normal geometry→coupled normal solve→Euler”五阶段执行。`last_step.contacts` 返回每个检测接触的双方geom/body、当前点/frame/J、实际normal force和双方COM world wrench；零力行不删除。`raw_contact_fields` 提供静态slot、完整dual matrix和求解诊断。`capabilities` 明示condim1/非负margin域、容量和 `normal-dual-active-set-v1`，source iterations作为face-solve预算，非原生Newton迭代。状态与接触力共同接受，求解/容量/晚回读失败整批回滚。当前仍有HOST调度和NumPy观察，不称全设备训练。 T3b含新配对时在common contact rows前增加extended manifold，合计6launch；仅原六类保持5launch。新pair预留2/2/24槽，总G128/P16/C32不变。接触ordinal标记为current-manifold-local-ordinal，不保证跨精度或跨步相同编号；完整当前J、共同QP及原子发布复用同一管线。

## 身份、坐标和发布

编译记录保留原body/joint/geom ID和名字、qpos/dof地址、关节参考值、主惯量坐标和COM映射。原始top-level XML、规范化spec归档与独立MJB都保存；不声称保留了所有include文件原始字节。`fresh_native_model()` 从拥有的MJB重建，之后不依赖源路径。公开的 `mj_spec/mj_model` 本身是可变对象，运行时使用独立模型，避免timestep或参数互相污染。

Phymeo浮根线速度位于根COM且在世界坐标下，角速度也在世界坐标下；原生MuJoCo自由关节qvel使用原点世界线速度与局部角速度。记录提供双向映射，不能只交换四元数元素就当完整速度转换。

共同协议统一方法与发布约定，不统一各后端的观测字段和控制schema；Env Task仍负责显式动作与坐标适配。所有快照是独立只读数据。HOST/TYX统一入口使用原 `RobotCommand` / `FloatingRobotCommand`；MuJoCo使用显式原生 `MuJoCoControl`。`step`给出完整world接受掩码。CPU原生模式支持已发布world保留的部分失败；GPU原生模式在未发布buffer完成整个批次，容量或回读失败保持全批原状态。

MuJoCo-Warp在回读前检查contact/constraint计数，因为对应版本的底层回读会截断溢出；constraint行数必须严格小于容量，覆盖上游恰满时提前返回的边界。请求控制与实际存储控制分别保留，FP32溢出在替换整批控制前拒绝。实际GPU接触字段和力存入 `last_step`；端点快照的几何/力来自明确标记的detached CPU `mj_forward`。这两者不混称整步冲量。TYX在设备积分核内用两FP32 high/comp作Kahan累计，发布high-comp并核前后pair与实际递推；运动和力仍FP32。仍要求高位每步增加。MuJoCo-Warp保留自己的实际设备累计时间，不能把请求dt当作精确设备累计时刻。

## 资产转换与 SceneDeclaration 的支持范围

MuJoCo到Phymeo资产转换支持单个固定树或自由根、每活动body一个hinge/slide、球/胶囊/盒子、惯量主轴与偏心COM、浮根标量关节armature/damping、对称限幅的单位直接motor。显式contact pair/exclude、禁用actuator组、复杂传动、未折叠固定子body、球关节、tendon/equality、固定根非零armature/damping等会给出明确lowering问题。`require_asset=False`仍可在原生MuJoCo运行合法原模型。

旧SceneDeclaration首域仍是每world一个独立关节系统与有限静态环境；其self_collision、multi_articulation_world等能力报告仍有效。当前多参与者与刚柔入口另由ParticipantSceneDeclaration/D5提供，不能将旧入口的拒绝项写成整个框架未实现，也不能通过多次独立step冒充共同事务。
