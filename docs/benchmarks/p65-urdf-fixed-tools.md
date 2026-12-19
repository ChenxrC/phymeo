# 固定工具随关节运动与受力

含合法 `fixed` 关节的本地 URDF 可直接交给 `load_urdf` 或 `RobotPayloadScene.from_urdf`。固定工具可连接于活动连杆、另一固定工具或静止基座。新的活动关节也可以安装在固定转接座上。每个活动关节仍只有一个有界旋转或移动坐标。完整惯性张量按 URDF 的惯性原点朝向旋入刚体组，偏置质量按平行轴定理合并。动力学以合成质心和主惯量工作。

原始链接名、工具坐标和材料点依然可读。即使多个源链接有相同的碰撞元素名，各自也有独立的碰撞键。各活动组按真实父子关系传力。静止固定链的碰撞点使用世界坐标，其质量不进入活动系统。

```python
from phymeo.builders.urdf import load_urdf
from phymeo.dynamics.robot_kinematics import point_jacobians

arm = load_urdf(path)
site = arm.sites["probe"]
tip_local = arm.authored_to_model_points("probe", [[0.03125, 0, 0]])
Jv, Jw = point_jacobians(arm.model, q, [site.link_index], tip_local)
position, rotation = arm.authored_link_pose("probe", q)
collision_poses = arm.collision_motion(q)
```

`collapse_fixed_joints=None` 是默认设置，有固定关节才进行上述分组。纯标量老资产默认沿用原链接局部轴。对于没有固定关节但有完整、非对角惯量的资产，可显式指定 `True` 选择主轴表示与原链接读回。显式 `False` 仍使用原严格导入器。固定工具可以省略质量，活动组的合计质量和主惯量必须有效。带控制语义的 `mimic`、阻尼或传动扩展由常规入口具名拒绝。经典 Panda 的专用入口继续单独检查已知手指关系。圆柱和本地闭合 OBJ 可以随工具更新几何。交互场景的结构载荷限定于已有反力核支持的球、有限胶囊和正交箱。
