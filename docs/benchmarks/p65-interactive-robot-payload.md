# 向同一个机器人场景发命令

`phymeo.runtime.robot_payload_scene.RobotPayloadScene` 在 HOST 上把导入的固定基座关节树、一个有质量和惯量的自由球或长方体、一个固定有限长方体桌面推进一个物理步。构造时交入真实 `RobotState`、`RigidBodyState`、物体尺寸和质量、桌面位姿与尺寸、每个关节的驱动增益和上限。通用 URDF 使用 `from_urdf(path, **scene_options)`，已折叠官方固定帧的经典 Panda 可传 `loader=load_panda`。

```python
from phymeo.runtime.robot_payload_scene import RobotPayloadScene

session = RobotPayloadScene.from_urdf(urdf_path, **scene_options)
before = session.observe()
session.step(target_q, target_velocity=target_v, effort_limit=effort_limits)
after, snapshot = session.observe_scene()
print(after.time_s, after.q, after.payload_position_m)
print(after.load_time_s, after.pad_normal_loads_N, after.fixed_table_wrench)
image = camera.capture(snapshot.model, snapshot.poses, position_m=eye, orientation_xyzw=camera_xyzw)
```

`step` 返回的位姿和速度属于本次已接受步末。力与实际采用的目标、速度、力限属于 `load_time_s` 对应的步首。初始观测的载荷时间为 `None`。省略 `feedforward` 时驱动补偿关节偏置，显式传全零向量可切换成无补偿。预测器只选择本步限幅后的驱动。实际的关节质量矩阵同时承担指面、连杆与台面的反力，自由物体使用本体主惯量、重力和同一步的实际合力矩。失败保留上次发布的完整状态、受力及时间。读出的数值数组只读。

`PadFace.named(link_name, collision_name, axis, side, offsets_m)` 每次构造场景都从这份资产的原链接和碰撞元素名重新绑定。两个名称必须唯一匹配。URDF 或 MJCF 为匿名碰撞体生成的序号名只能通过本模型的数字键选择。显式写在源资产中的名字可以使用相同拼写。如果材料缺失、歧义或重复选中，开始求解前就会报错。`PadFace(shape_key, axis, side, offsets_m)` 使用当前模型自己的数字键，在实际长方体碰撞形状的一面上选取有限材料点。偏移沿其余两个局部轴，按轴号从小到大排列。每点有指定的材料刚度与阻尼。该形状对自由物体使用这些点，避免整形状重复施力。它对桌面的碰撞仍单独计算。其余连杆支持球、有限胶囊和正交箱。均匀自由箱的桌面载荷沿有限顶面的八个材料角点计算，越出台面占地或沉到底面以下会拒绝该步。自由球使用有限桌面最近点。这里的检测在入步采样，不包含连续防穿透或机器人自碰撞。

`observe_scene()` 在同一场景发布锁内返回最新的物理读数与几何快照。另一个操作者若在本次观测前完成步进，返回的是该次已接受步，`step_number` 和 `target_q` 可辨认其来源。之后任一线程继续推进，已保留的这对读数仍对应同一物理步末。只取几何时，`geometry()` 保留资产原来的碰撞键，并为自由物体和桌面分配独立刚体键。返回的同刻模型、世界材料点、名称和键可直接交给几何消费者。世界坐标用米，四元数按 XYZW，从本体旋转到世界。

## 抓起后修改放置距离

可用相同入口更换物体，或在实际离台后输入新目的地。去掉 `--interactive` 时使用预设的 55 mm 输入。每份 JSON 含初始、夹合、抬起、改目标、搬运、张开与最终七次已接受事件，每次均保存 21 个形状的键、实际世界材料点和注册数据。力的采样时刻、关节及自由体状态独立标明。

```powershell
python examples/robot_payload_pick_place.py --shape box --output session-box.json
python examples/robot_payload_pick_place.py --shape sphere --interactive --output session-sphere.json
```
