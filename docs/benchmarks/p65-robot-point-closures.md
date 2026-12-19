# 固定树点闭环、四杆反力与驱动功

`RobotPointClosure(first, second, axes_world)` 连接两个 RobotSite 的位置。每个点可属于一个活动 link，也可在世界固定。`axes_world` 的一至三行是世界坐标中的正交单位方向，默认三行单位阵。对每个方向，两个点在该方向投影相同。两个方向可闭合平面四杆，同时保留其转动自由度。多个点约束可以在同一步联合施加。[公开入口](../../src/phymeo/solvers/robot_closure.py)

```python
import numpy as np

from phymeo.sensors import RobotSite
from phymeo.solvers.robot_closure import RobotPointClosure, step_robot_closures

pin = RobotPointClosure(RobotSite(1, (1, 0, 0)), RobotSite(2, (0.5, 0, 0)), np.eye(3)[:2])
step = step_robot_closures(model, state, inputs, [pin], 1 / 256)
if step.report.accepted:
    state = step.state
    force_on_first = step.reaction.force_first_world[0]
```

## 力与步进

用 B 表示方向投影后的两点线雅可比之差，g 表示相应的位置残差，其中第一点取正。初始状态须满足 g=0、Bv=0 至给定公差。求解器使用固定树的完整 M、重力和惯性偏置、当前关节驱动力及各本体的外部 COM 载荷。它沿祖先链解析求取 Ḃv，将约束加速度 Ba+Ḃv=0 与树的运动方程联立。约束空间矩阵为 B M⁻¹ Bᵀ。按各行的有效逆质量归一化后检查秩，并保留原有质量求解的残差检查。[树质量与惯性偏置](../../src/phymeo/dynamics/robot_dynamics.py) · [点雅可比](../../src/phymeo/dynamics/robot_kinematics.py)

`reaction.multipliers` 是步初每个投影方向的乘子，单位 N。`force_first_world`、`force_second_world` 是施加于各点的等大反向世界力，`generalized_force` 为 Bᵀλ。`power_first_w` 和 `power_second_w` 分别用各点步初速度计算。速度先更新，随后推进关节位置。非线性位置残差经质量加权迭代校正，末速度再投影到新姿态的切空间。步末的 `position_correction`、`velocity_projection_impulse` 和 `velocity_residual_m_s` 分开读回。输入状态失配、约束死点、重复约束失秩或投影无法收敛时拒步，可用同一原始状态重试。[解析、秩与重试用例](../../tests/robotics/test_robot_point_closure.py)
