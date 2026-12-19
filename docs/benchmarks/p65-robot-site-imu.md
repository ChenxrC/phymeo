# 关节树站点 IMU 的比力、角速率和采样时刻

`measure_robot_imu(model, state, generalized_acceleration, site, *, time_s)` 在给定物理时刻读取一个理想 IMU。返回 `time_s`、`specific_force_m_s2` 和 `angular_velocity_rad_s`。后两项是站点局部坐标下的三分量输出。`RobotSite` 的安装位置从本体原点量起，XYZW 单位四元数将站点轴映到本体轴。固定树沿用 link 索引。浮动树的物理根为 body 0，后续索引对应各子 link。索引 None 表示安装于静止世界。[IMU 入口](../../src/phymeo/sensors/robot_imu.py) · [站点坐标](../../src/phymeo/sensors/robot_frame.py)

```python
from phymeo.sensors import RobotSite
from phymeo.sensors.robot_imu import measure_robot_imu
from phymeo.solvers.robot_closure import step_robot_closures

before = state
step = step_robot_closures(model, before, loads, closures, dt)
if step.report.accepted:
    imu = measure_robot_imu(model, before, step.reaction.acceleration, RobotSite(0), time_s=t)
    state = step.state
```

## 同一时刻的物理量

令 r=R(p站−p质心)，其中安装点和质心偏心都以本体坐标给出。安装点世界加速度为 aCOM+α×r+ω×(ω×r)。从中减去模型世界重力 g，再旋入站点坐标，得到比力。世界角速率 ω 也旋入同一站点坐标。自由落体读数为零，静止支撑读数为旋入传感器坐标的 −g。模型中的质量与主惯量通过实际求解的线、角加速度影响传感器。

固定树的广义加速度是各标量 q 的二阶导数。浮动树前六项是世界根质心加速度与世界角加速度。时间参数由调用者给出，q、v 和广义加速度须属于该时刻。闭环步给出的反力/加速度位于**步初**，与上例的 before 配对。浮动树也可对新接受状态与当时载荷重新求 `floating_dynamics_terms`，获得步末即时样本。[闭环反力时刻](p65-robot-point-closures.md) · [浮动树动力学](p65-floating-tree-dynamics.md)
