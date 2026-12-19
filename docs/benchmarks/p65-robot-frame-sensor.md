# 固定基座机器人在移动参考系中的 site 读数

`measure_relative_site` 从同一个已发布的 RobotState 读取 q、v，给出目标在参考 site 中的位置、朝向以及相对线速度和角速度。两个 site 可以在世界、同一连杆或不同支链上。局部位置使用米，单位四元数按 XYZW 排列。[公开接口](../../src/phymeo/sensors/robot_frame.py)

```python
from phymeo.sensors import RobotSite, measure_relative_site

reference = RobotSite(0, (0.25, 0.0, 0.0))
target = RobotSite(None, (0.0, 0.5, 0.0))
measurement = measure_relative_site(model, step.state.domains["robot"], reference, target)
position = measurement.position_m
orientation = measurement.rotation
velocity = measurement.linear_velocity_m_s
spin = measurement.angular_velocity_rad_s
```

`rotation` 将目标坐标轴映到参考坐标轴。令 d=pT−pR，Rr、Rt 分别为两个 site 到世界的旋转。四个输出依次为 Rrᵀd、RrᵀRt、Rrᵀ(vT−vR−ωR×d)、Rrᵀ(ωT−ωR)。线速度是参考坐标内位置的时间导数。vR 和 vT 按各自的局部偏心点计算。世界 site 的线、角速度均为零。USD 入关节锚点有偏置时，先用资产的 authored_to_model_points 将源连杆局部点转换到 RobotModel 的 link 坐标。[点与角雅可比](../../src/phymeo/dynamics/robot_kinematics.py) · [USD 源坐标转换](../../src/phymeo/builders/usd.py)
