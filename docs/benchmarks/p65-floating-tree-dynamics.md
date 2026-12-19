# 浮动树的内部驱动、根反作用与惯性偏置

`step_floating_robot(model,state,inputs,dt)` 推进一个物理浮动根和零至多个标量转动或移动关节。输入 `FloatingRobotInputs(effort,force,torque)` 的 effort 按子关节排序，单位分别为 N·m 和 N。后两项按根、子体顺序给定，均以世界轴表达，torque 的参考点为各自质心。重力来自模型，根和子树须使用同一世界重力。`FloatingRobotInputs.zeros(n)` 为 n 个子关节创建零载荷。无子链时使用原有单刚体步进器。[公共实现](../../src/phymeo/solvers/floating_tree.py) · [浮动根状态与速度约定](p65-floating-robot.md)

```python
import numpy as np
from phymeo.solvers.floating_tree import FloatingRobotInputs, floating_dynamics_terms, step_floating_robot

# model 含一根一子，按资产定义质量、坐标与初速。
loads = FloatingRobotInputs(np.array([3.0]), np.zeros((2, 3)), np.zeros((2, 3)))
terms = floating_dynamics_terms(model, state, loads)
acceleration = terms.acceleration
result = step_floating_robot(model, state, loads, 1 / 8)
```

## 同一步的动力学方程

广义速度依次为根质心世界速度、根世界角速度、子关节速度。对每个本体使用关于其质心的线、角雅可比 Jv 和 Jω，世界惯量为 I=R diag(Ib) Rᵀ。完整质量矩阵累加 m JvᵀJv+Jωᵀ I Jω。外力与力偶按虚功投影到所有列，内部驱动仅加到对应的标量关节列。求解器复用固定树的稠密质量组装、正定性检查和归一化残差门槛。[共同质量与求解实现](../../src/phymeo/dynamics/robot_dynamics.py)

偏置从零广义加速度的实际世界运动递推。根质心加速度为零，偏心根原点仍有 −ω×(ω×Rc) 加速度。子体原点包含父角加速度和向心项，移动关节还带 2ω父×(轴·关节速度)，转动关节的角加速度带 ω父×(轴·关节速度)。将各本体的 m(aCOM−g) 与 Iα+ω×Iω 投影得 bias。诊断返回 mass_matrix、bias、applied 和 acceleration，满足 M a+bias=applied。内部驱动通过质量矩阵交叉块使根与其他活动关节共同响应。

每步先更新全部速度，再用末速度推进根质心、姿态和各关节。根姿态按世界角速度左乘指数映射，由质心位移及姿态变化还原偏心原点。数值失败时返回未推进的输入状态。该入口是 NumPy FP64 的稠密参考求解，覆盖具有正质量、物理主惯量和合法拓扑的标量活动树。[公开状态与质心雅可比](../../src/phymeo/dynamics/floating_robot.py)
