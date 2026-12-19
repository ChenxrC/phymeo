# 浮动根、分支运动学与单刚体自由飞行

根本体的世界原点、质心和任意安装点可以是三个不同的位置。设根质心在本体坐标为 c，根原点为 p、朝向为 R。世界质心在 p+Rc，原点速度为 vCOM−ω×Rc。给定 c=(1/8,0,0) m、单位朝向、vCOM=(0,1/4,0) m/s 和 ω=(0,0,2) rad/s，根原点瞬时静止。本体 X 坐标为 1/4 m 和 −1/8 m 的点分别以 +1/2 和 −1/4 m/s 沿世界 Y 运动。[Newton 1.7 的速度参照点](https://newton-physics.github.io/newton/1.7.0/concepts/conventions.html)

## 向树提供根状态

`FloatingRobotModel(root, root_com_m, children=None)` 接收单个具有正质量的 FP64 RigidBodyModel 和可选的 RobotModel 标量关节树。根惯量为根本体系中关于其质心的主惯量。世界线、角速度单位分别为 m/s、rad/s。q 以根原点 xyz、根到世界的 XYZW 单位四元数开始，后接各标量关节坐标。v 以世界质心线速度和世界角速度开始，后接关节速度。根占 body 0，子树原 link i 对应 body i+1，原 parent −1 的支链连在根本体系。位置、惯量和状态数组使用 FP64。[类型和运动学](../../src/phymeo/dynamics/floating_robot.py)

```python
import numpy as np

from phymeo.core.rigid import RigidBodyInputs, RigidBodyModel
from phymeo.dynamics.floating_robot import (
    FloatingRobotModel, FloatingRobotState, floating_kinematics, floating_point_jacobians,
)
from phymeo.solvers.free_root import step_free_root

root = RigidBodyModel(np.array([0.5]), np.array([[0.25, 0.375, 0.5]]), np.zeros(3))
model = FloatingRobotModel(root, np.array([0.125, 0, 0]))
state = FloatingRobotState(np.array([0., 0, 0, 0, 0, 0, 1]), np.array([0., 0.25, 0, 0, 0, 2]))
frames = floating_kinematics(model, state)
linear, angular = floating_point_jacobians(model, state, [0], np.array([[0.25, 0., 0.]]))
world_point_velocity = linear[0] @ state.v
step = step_free_root(model, state, RigidBodyInputs.zeros(1), 1 / 32)
```

`frames.position` 和 `frames.rotation` 给出每个本体原点与本体到世界的旋转矩阵。`com_position`、`origin_velocity`、`com_velocity` 和 `angular_velocity` 对应同一时刻、同一世界坐标系。`floating_point_jacobians` 为每个本体局部点返回两个 3×(6+n) 矩阵。每对矩阵的列次序等于 v，点力 F 与自由力偶 T 对应的广义载荷为 JvᵀF+JωᵀT。[浮动树示例](../../tests/robotics/test_floating_robot.py)

## 单个自由根的逐步运动

`step_free_root` 用现有刚体步进器推进质量、主惯量、重力和外部 COM 载荷。它返回 StepResult，每次接受后读回新的根原点、XYZW、质心速度和角速度。16 个 1/32 s 无载子步后，质心到达 (1/8,1/8,0) m，Phymeo 主轴自转角为 1 rad，原点在 ((1−cos 1)/8,(1−sin 1)/8,0) m。加载留出使用 2 kg、Izz=1/2 kg·m²、净力 (4,−2,−2) N、力矩 (0,0,1) N·m，再用非主轴角速度检查无载陀螺加速度。[单刚体推进](../../src/phymeo/solvers/free_root.py) · [解析逐步用例](../../tests/robotics/test_free_root_dynamics.py)
