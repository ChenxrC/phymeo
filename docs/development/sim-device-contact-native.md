# PR06-D / V20：公共 compliant 接触与独立 MuJoCo-TYX 入口

本页记录新增源码和可复现验收入口。作者只编写和阅读本地文件，没有执行项目；实际
通过范围由主任务串行测试输出决定。两条物理路径分别验收，不互相借用成功结论。

## 一种公共 Model 的真实设备接触

`DeviceContacts` 接受 `ModelBuilder` 产生的一个世界、一个固定基座普通标量 URDF、
一个固定有限 Box/Sphere 支撑和一个 active `CoupledPair`。材料必须是该 pair 中
显式的 `RobotContactMaterial`；不把 rigid `ContactMaterial` 的 μ/restitution
冲量合同转换为 compliant 弹簧。支撑完整尺寸、形状局部 pose 和实例 pose 都进入
同一 `SceneDeclaration`；没有移动支撑、无限 Plane 或额外未声明的对象。

```python
from phymeo import sim
from phymeo.constraints.robot_contact import RobotContactMaterial
from phymeo.sim._device_contacts import DeviceContacts

b = sim.ModelBuilder(world_key=17, gravity=(0, 0, 0))
robot = b.add_urdf("slider.urdf")
support = b.add_body(
    sim.RigidBody((sim.Shape("support", sim.Box((2, 2, .25))),), fixed=True),
    base_position=(0, 0, -.125),
)
b.add_coupled_pair(robot, support, material=RobotContactMaterial(64, 0, 0))
model = b.finalize()
control = model.control()
with DeviceContacts(model, mode="cuda", joint_limits="metadata_only") as solver:
    observation = solver.advance(control.freeze(), 1 / 128)
    state = observation.frame
    forces = observation.contact
    assert forces.exit_tick == state.tick
```

例中的 URDF 必须含真实碰撞球；完整 2 kg slider/支撑声明在
`tests/sim_v1/test_device_contacts.py::public_contact_model`，不依赖外部资产。
`DeviceContacts.declaration` 是同一次 lowering 的独立副本，可显式交给
`compile_scene(..., backend="host")` 做同材料、同几何的有限轨迹对照。HOST 的
限位拒步与 resident 缺少 joint-stop law 仍不同，因此必须显式
`joint_limits="metadata_only"`，且不能从内域三步对照推广为全域等价。

实际链路是 `_world_spec/_tyx_geometry` 原 lowering → `TyxWorldBatch` →
`prepare_contacts(narrow_phase="device_patch", sampling="discrete_entry")` → 一次
`step_contacts`。不经过 CompiledScene 默认的 host_patch 接触调用，也不在失败后换
HOST 搜索。原 TYX broad/narrow phase 后，现有 HOST 材料点/Jacobian 力与力矩装配
仍然存在，最后由 TYX 完整动力学推进；不能称为全设备接触力装配。

`advance` 返回同一锁内的 `DeviceContactObservation(frame, contact)`。frame 维持
完整公共 Model ID、FP32 状态和 generation；固定支撑贡献零 Q/V/D，未把另一个动态
实体的状态丢掉。contact 是原 `ResidentContactReceipt` 的独立副本，包含实际
entry/accepted state、合力/力矩、generalized force、static reaction 和 query 差分。
重复 `observe()` 返回新 receipt header tree，修改一次读出的数组形状不会污染 owner。

接收完整原 mask 后，再核对 tick、有效 dt、accepted q/v，以及 device query 与
broad result 的 world/tick/epoch/shape revision/pair 一致性。实际已接受后发现错帧，
保持 `accepted_worlds={world: True}`，公共确认帧不替换，必须 reset；不会称为回滚。
被拒本步可以有新诊断 query，但保留旧 accepted receipt；它不冒充本步已接受的力。

容量分别是 broad `candidate_capacity`、每世界受力 `site_capacity` 和设备 patch
`device_patch_site_capacity`。后两者含义不同；零力站点也占原容量。均不截断来通过。
新增零 site-capacity 用例要求无物理帧发布，错 tick/epoch 用例要求已提交后锁定恢复。

## V15/V16 external 的具体缺口

该设备驱动仅有 `prepare_contacts(model, bindings, materials, ...)` 和
`step_contacts(plan, h)`，没有接收外部 `RigidContactPacket` 或第三方 witnesses 的
通道。原 plan 在当前 accepted bank 内部查询并核对 source，才做力装配。把已有
external 包传入时忽略它、再做一次 internal query，不能算 external 资格。

最小可复现拒绝：

```python
DeviceContacts(model, mode="cuda", contact_mode="external",
               joint_limits="metadata_only")  # 分配前 ValueError
solver.advance(control.freeze(), h, external_contacts=packet)  # 推进前 ValueError
```

再者，V15/V16 的 μ=0 球/无限水平面冲量合同、body-origin Q 和 COM V，与此固定
articulation/有限支撑/compliant law 不同。支持前者需要同事务 external packet
接收、issuer/owner/generation/epoch/几何源/步长/完整容量验证，以及对应的实际物理
响应驱动。当前代码均不以重算、有限 box 替换无限 plane 或软弹簧替换冲量补齐此缺口。
因此这里的通过项只能记为 V20 的一个明确 internal 子域，不能记 V15/V16 已通过。

## 独立原生 MuJoCo-TYX 接口

`DeviceMuJoCo` 复用现有真实代码：

| 阶段 | 具体入口 | 保留的合同 |
|---|---|---|
| CPU 编译 XML/VFS | `builders/mujoco_compiler.py::compile_mujoco_xml(require_asset=False)` | 完整 native MJB 与 source archive；不是 Phymeo articulation-only 资产 |
| admitted native decode | `backends/mujoco_tyx/_model.py::compile_model`，由 runtime 调用 | 原 domain/primitive/actuator/constraint 资格检查；不因入口名放宽 |
| 运行时选择 | `backends/mujoco_runtime.py::MuJoCoRuntime(..., implementation="tyx")` | 真实 `MuJoCoTyxRuntime`，显式 interpret/CUDA，没有 Warp/CPU fallback |
| 控制与一步 | `MuJoCoControl` → `set_controls` → `step` 一次 | native actuator 顺序、qfrc/xfrc；原 compiled timestep |
| 状态与力 | `_mujoco_tyx_runtime.py::integration_snapshot` 与原 last_step | accepted FP32 integration state + entry-time constraint receipt；不重算 endpoint |

```python
from phymeo.backends.mujoco_runtime import MuJoCoControl
from phymeo.sim._device_mujoco import DeviceMuJoCo

with DeviceMuJoCo.from_xml(xml, mode="cuda", world_key=17) as solver:
    frame = solver.advance(MuJoCoControl([1.0]))
    qpos, qvel = frame.qpos, frame.qvel
    receipt = frame.receipt
```

`xml` 的完整小案例在 `tests/sim_v1/test_device_mujoco.py::native_xml`。直接构造也
接受 `MuJoCoCompilation`，重新拥有并核对 MJB/archive 字节 SHA。该独立入口要求
native 控制，返回明确的 `NativeDeviceFrame`，不把 WXYZ/root-local native 坐标
当作现有 Model 的 XYZW/world-COM 布局。时钟沿原运行时的 compensated FP32 clock；
帧分别报告 source dt 和 kernel FP32 dt。

源 step 接受后还必须读回匹配 world/tick/时间区间/原 h/backend/phase 的 receipt，
然后才发布确认帧；原生错误保留实际接受证据并要求恢复。reset 从同一冻结编译字节
重建并核对最初 native 状态。`native`/`receipt` 每次返回独立 header tree。

**此条仍是独立 native XML/MJB，未完成“同一 sim.Model 切后端”。** 现有
`sim.read_mjcf` 使用 `builders/mjcf.py` 的 articulation-only 解析合同，拒绝 actuator、
defaults/includes 等超域语义；Model 的 D 是 Phymeo bounded-PD 通道。相同 nq/nv
不能证明 native actuator 顺序、gear、activation、控制限幅或质量/坐标一致。
这里明确拒绝把 Model/AssetRecord 直接传入 DeviceMuJoCo，不做未经验证的控制映射。
未来需冻结完整 native source 字节、核对修改/placement/重排/子集驱动/质量/坐标映射，
才能增加同 Model 的合法选择入口。

另有一个严格共享源的交叉验收
`test_same_self_contained_mjcf_undriven_slide_cross_entry`：同一自包含 MJCF 的原始
字节分别交给 `ModelBuilder.add_mjcf` 与 `DeviceMuJoCo.from_xml`，核对 source SHA、
标量 Q/V 地址、joint 名称、坐标变换、2 kg 质量及 COM/inertia。零重力、限位内的
自由滑轨连续四步遵守独立匀速公式。控制仍显式分开：Phymeo 侧完整 D 通道的
kp/kd/cap 全为零，native 侧无 actuator、控制向量为空。该用例没有子集驱动或位置
修改映射，不能当作任意 Model 转 native 的资格。

## 能力矩阵与环境资格

| 绑定 | 物理模型/接触律 | 原生设备路线 | 本次资格 |
|---|---|---|---|
| `DeviceTyx` | 普通固定 Model、无接触、无 joint stop | 原 resident fixed-tree | 已有独立文件，不被本次改写 |
| `DeviceContacts` | 公共 CoupledPair，同 compliant law、有限静态支撑 | resident internal device_patch；HOST 力装配 | 新实现与真实测试，执行结果待主任务填写 |
| `DeviceMuJoCo` | 独立 native XML/MJB、原 MuJoCo-derived constraint law | 原 `MuJoCoTyxRuntime`，FP32 | 新实现与真实测试；不算同 Model 等价 |
| bundled `MuJoCoTyxSolver` | 原 `mujoco.MjModel` 与随包 `src/mujoco_tyx/` | `external_mujoco_tyx.py::_load_engine`、`_mujoco_gpu.py`，原 Stepper device frame | 现有不同的 3.8.0/25cpuwhile profile；本次未改绑、未重测 |
| external V16 | 外部刚体接触包、原 μ=0 球/无限面冲量律 | 本绑定无对应输入/响应通道 | 明确未支持，不以内部分支代替 |
| MUSA / AOT | 各有原生 profile/artifact 条件 | 新绑定不宣称支持 | 新 wrapper 均拒绝；底层其它路线不自动继承资格 |

旧 MuJoCoTyxRuntime 的准备 profile 是 MuJoCo 3.3.7 + `requirements/tyx.txt` 的
99f6df7 pin。MuJoCo 的精确安装依赖在 `requirements/mujoco.lock`。新的 bundled
`MuJoCoTyxSolver` 则是 `requirements/tyx-core-solver.txt` 的 MuJoCo 3.8.0 +
25cpuwhile，不应将两个环境合并来通过测试。

本机定向只读检查找到主 `.venv` 的旧 TYX pin；另有
`C:/Users/38347/Documents/ChatGPT/tyx/.venv-integration/Scripts/python.exe`，
Python 3.12.14、tyx-compute 0.2.0a1，direct_url 是本地源码目录，**不足以证明是
25cpuwhile**。这次定向库存未定位到 MuJoCo 安装或 25cpuwhile wheel；部分旧 TYX
输出目录受 ACL 限制，未绕过访问。不能把未发现说成全机不存在。
25cpuwhile 的仓库记录 SHA 为
`98be6a2dd5e2bf252c6c9a5bf310ae1e6785e903667e751486377ad5b877f302`，
见 [bundled 求解器安装合同](external-mujoco-tyx.md)。未使用网络查找或安装包。
随后主任务已定位 uv archive 中的 MuJoCo 3.3.7，并计划建立独立 Python 3.12/旧 TYX
环境；此作者未验证新环境安装或运行结果，以主任务的实际执行记录为准。

## 串行验收命令

先按 [PR06 环境页](sim-device-tyx.md) 选择绝对解释器、当前 worktree `PYTHONPATH`
和 artifacts/tmp 的 TEMP/TMP。以下参数中的 `$devicePython` 必须是实际选定的
旧 resident profile 解释器；MuJoCo 两个真实测试另外要求其已安装 MuJoCo 3.3.7。

```powershell
& $devicePython -m pytest tests/sim_v1/test_device_contacts.py tests/sim_v1/test_device_mujoco.py -m 'not tyx' -q
& $devicePython -m pytest tests/sim_v1/test_device_contacts.py --require-tyx --tyx-mode interpret -q
& $devicePython -m pytest tests/sim_v1/test_device_contacts.py --require-tyx --tyx-mode cuda -q
& $devicePython -m pytest tests/sim_v1/test_device_mujoco.py --require-tyx --tyx-mode interpret -q
& $devicePython -m pytest tests/sim_v1/test_device_mujoco.py --require-tyx --tyx-mode cuda -q
```

核心目标：`test_public_model_device_patch_same_compliant_declaration` 连续三步独立
compliant 公式+同 declaration HOST 对照，禁止设备几何回落 HOST；
`test_native_slider_real_tyx_once_without_cpu_step` 用独立质量/力公式，禁止 mj_step、
mj_forward 和 endpoint snapshot 进入 TYX 推进；
`test_native_contact_uses_its_own_constraint_law` 用同 native XML 对照 CPU MuJoCo。
`test_same_self_contained_mjcf_undriven_slide_cross_entry` 另核对共享源的无驱动内域。
三个 native 实测不因缺 MuJoCo 自动 skip；缺依赖应显式失败或先按统一执行计划配置。
容量/错收据/epoch/external 拒绝与 reset 另有专项用例。未出具性能数据，不能借旧
benchmark 或单模型短轨迹宣称通用机器人、训练吞吐或整套 V20 已完成。
