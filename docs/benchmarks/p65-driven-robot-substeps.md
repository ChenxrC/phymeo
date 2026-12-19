# 固定基座机器人的止挡载荷与按物理子步延迟的 PD

在 HOST 上，`DrivenRobotProgram` 把关节止挡、带延迟的执行器命令和外部载荷送进同一个固定基座机器人子步。每一行都能读回执行器力、止挡力、各自的冲量和积分后实际发布的关节状态。[公开模块](../../src/phymeo/solvers/driven_robot.py) · [专项测试](../../tests/robotics/test_driven_robot.py)

## 物理子步

1. 用本子步开始时的 q、v 计算止挡。越下限时弹簧给正向广义力，越上限时给负向广义力。阻尼仅在越界且继续向外时作用。离开止挡的首个子步卸载。
2. 从队列读取目标位置、目标速度和前馈三项。延迟为 d 时使用 d 个物理子步前输入的整包。默认初始历史重复初始位置、零目标速度、零前馈，也可用 `initial_state(..., prehistory=array)` 明确传入。独立外部载荷、止挡、本步反馈 q 与 v 都取自当前步。
3. 设质量矩阵为 M，本步开始时的动力学偏置为 b，外部广义力与止挡力的和为 F。在速度 u 上联立求解 M(u−v)=h(τ+F−b) 与 τ=clip[kp(q*−q−hu)+kd(v*−u)+ff]。限幅只作用在执行器 τ 上。公共 RobotWorkspace 用持有的 τ、止挡和原始外力/力矩推进实际状态。
4. 事务接受后，`SceneState.history[domain + "/drive_queue"]` 保存下一步的队列，形状为 (d, 3, DOF)，最老命令在前。零延迟无需缓冲。若整帧中途失败，返回帧初 q、v 和队列，诊断中已尝试的子步数可定位第一次失败。

```python
from phymeo import JointLimits, RobotState, StepSettings
from phymeo.solvers.driven_robot import DrivenRobotProgram

p = DrivenRobotProgram(model, kp=kp, kd=kd, effort_limit=cap,
                       limits=JointLimits(lower, upper, stiffness=2000., damping=5.),
                       delay_steps=2)
s = p.initial_state(RobotState(q0, v0))
f = p.inputs(q_target, v_target, feedforward=ff, loads=external_robot_inputs)
with p.stepper(StepSettings(substeps=4, record_substeps=True)) as rt:
    result = rt.step(s, f, 0.04)
    assert result.report.accepted
    last = result.report.substeps[-1].diagnostics
    motor_impulse = last["actuator_impulse"]
    stop_impulse = last["stop_impulse"]
    actual = result.state.domains["robot"]
```

示例的命令在这一帧的四个子步保持恒定。要在第 k 个物理步改命令，可用单子步帧推进到 k，再传入新命令。角关节的力矩、冲量单位是 N·m 与 N·m·s，移动关节是 N 与 N·s。止挡诊断的偏差和弹簧势能在子步开始时采样，速度与位置在步末采样。
