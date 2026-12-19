# 设备接触与 MuJoCo-TYX 入口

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
