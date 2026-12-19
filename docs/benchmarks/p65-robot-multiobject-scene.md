# 一个 URDF 与多个自由物体的同一步接触

`ContactSceneBuilder.add_urdf` 将一个固定基座机器人和多个真实自由刚体放进同一 HOST 场景。全部接触读取同一入步状态。完整关节树汇总受力后只推进一次，所有自由体也各推进一次。原单物体 `RobotPayloadScene` 保持原样。支持加载并联 mimic 夹具不代表能在任意初态下保持连续双侧载荷。

## 公开入口与物理时间

```python
from phymeo.runtime.contact_scene import ContactSceneBuilder
from phymeo.runtime.robot_scene import RobotCommand

builder = ContactSceneBuilder()
# 注册普通 URDF，或显式选 load_panda / load_mimic_urdf。
builder.add_urdf(
    10, local_urdf, robot_state=initial_robot_state,
    kp=joint_kp, kd=joint_kd, effort_limit=motor_limits,
    pads=semantic_pad_faces, loader=asset_loader,
)
# 同一 builder 的 add_box / add_sphere 声明多个自由体和固定有限支撑。
# 每两个注册者都需 pair(..., RobotContactMaterial(...)) 或显式 None 排除。
with builder.build(backend="host") as scene:
    external = scene.inputs()
    external.rigid.force[scene.rigid_rows[0, payload_id]] = force_world_at_com
    external.rigid.torque[scene.rigid_rows[0, payload_id]] = torque_world_at_com
    frame = scene.step(
        dt_s,
        actions={10: RobotCommand(target_q, target_velocity=target_v,
                                  effort_limit=motor_caps, feedforward=joint_effort)},
        external=external,
    )
    reading, geometry = scene.observe_scene()
```

`RobotCommand(target_q, target_velocity=None, effort_limit=None, feedforward=None)` 使用资产的独立关节顺序，mimic 的命令只给独立驱动轴。省略 feedforward 时采用本步偏置补偿。显式给出时替换这项补偿，整个电机命令仍受额定力矩/力上限约束。自由体的外力、外力矩均为世界轴、作用于真实 COM。固定逆质量支撑保持不动并记录吸收的反力。

`frame.time_s`、`robots[address].q/v` 和 `frame.rigid` 是接受步末。`load_time_s`、`entry_q/v`、`entry_rigid`、驱动力与接触力属于该步入态。`loads.inputs` 仅按 `rigid_rows` 放置自由体/固定支撑载荷，机器人另读 `contact_effort`、`contact_effort_full` 与 `link_wrenches_world`，不能将它们再施一次。mimic 同时保留原树与约束每行的反力回执。

`observe_scene()` 在同一把锁内返回观测和完整 `CollisionModel` / `CollisionMotion`，供同刻测距或回放。`shape_key(robot_id, link_name, collision_name)` 在本次构建内重解析有来源的形状名。加载资产的局部 body ID 会避开场景 ID 重映射。`assets[(world, robot)]` 是独立的不可写数据快照，包含完整树、惯量、mimic 投影与偏置。`state` 和载荷输入数组返回独立副本，其余观测数组使用不可重新开启写权限的 bytes 缓冲。

## 支持范围

- 一棵固定基座树、一个 world、HOST。可通过显式 loader 复用普通、固定工具折叠、Panda 或 mimic 资产。返回值必须是 `RobotAsset` / `MimicRobotAsset` 或其合法子类，opaque 委托对象会拒绝。
- 自由体为 COM 居中的均匀实心球或任意世界姿态的主轴箱。有限支撑为同域固定形状。机器人接触复用实际 sphere、capsule 和 cuboid，其他形状在构建时报错。
- pad 仅在对动态物体时替代它对应的实体接触，避免双加。对支撑仍检测实际实体。非 pad 连杆、自由体互撞、有限台面均保留。
- 有机器人时 pair 只接受 `RobotContactMaterial` 或 None，拒绝混入 `NormalLayer`。旧无机器人入口继续使用自己的材料合同。
- 这是入步瞬时顺应接触，不做步内 CCD、任意自碰撞、软体、浮动基座或机器人 CUDA/interpret 求解。未声明的 pair、超限命令、超域姿态、无法确定法向及不支持参与者拒绝，所有已接受状态、时刻和几何不前进。
