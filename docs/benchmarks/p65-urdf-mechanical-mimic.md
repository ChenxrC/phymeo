# 一个驱动和两个受力关节

`phymeo.builders.mimic_urdf.load_mimic_urdf` 从本地 URDF 读取一条实际机械联动。有界旋转关节可连接同类旋转关节，有界移动关节可连接同类移动关节。驱动和从动关节既可属于不同分支，也可串联。乘数与偏置取自原文件。当前装载器也支持分叉和无环的多级联动，未知驱动、环、零乘数、空的可动区间及未知控制标签仍会被拒绝。[多行范围与原约束反力](p65-urdf-transmission-graphs.md)普通 `load_urdf` 与专用 `load_panda` 保持各自的公开合同。

令独立位置为 `u`，原树的坐标为 `q=P u+c`。从动坐标等于 `a*u_driver+b`，速度和加速度乘 `a`。几何和材料点使用完整原树的实际姿态，点雅可比为 `J P`，质量与偏置为 `Pᵀ M P`、`Pᵀ b`。每个源碰撞分量的实际世界力先回到其原链接，再将全轴广义载荷投影为 `Pᵀ Q`。电机只对独立轴施力。从动件的受力由本次惯性平衡恢复，独立方向上的合约束力和约束功为零。URDF 指定的从动电机额定力不限制刚性机构内部的传力。

```python
from phymeo.builders.mimic_urdf import load_mimic_urdf
from phymeo.runtime.robot_payload_scene import RobotPayloadScene

gripper = load_mimic_urdf(path)
scene = RobotPayloadScene(gripper, **scene_options)
obs = scene.step(target_q, effort_limit=motor_caps)
print(gripper.joint_names, obs.q, obs.full_q)
print(obs.mimic_loads.actuator_effort_full, obs.mimic_loads.constraint_effort_full)
```

`scene.step` 的位置、速度、增益和电机上限均按独立轴排列。`full_q/full_v` 则是所有物理轴的已接受步末读数。`mimic_loads` 属于 `load_time_s` 对应的入步。调用 `gripper.reduce_state(full_state)` 可检查已有全轴观测是否同时满足位置与速度关系。独立位置范围是驱动上下限与从动上下限逆映射后的交集，速度上限也计入乘数。若候选跨过该适用区间，场景保留所有先前状态和载荷。此接口不含限位冲击或齿隙、弹性和电机效率模型。
