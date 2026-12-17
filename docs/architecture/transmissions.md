# 传动库

执行器模型决定产生多大的力或力矩。传动决定模型读到什么运动量，以及这份出力施加到哪里。内置传动通过 `builder.add_actuator(..., transmission=...)` 选择，不需要用户实现类、计算雅可比或在仿真循环里手动施力。

## 选型

下面的 `ac` 表示 `phymeo.actuation`。旋转端口使用 rad、rad/s、N·m，直线端口使用 m、m/s、N。比例都从机构侧运动换算到执行器侧运动。

| 传动 | 绑定位置 | 执行器侧运动与出力 |
| --- | --- | --- |
| `ac.Direct()` | 一个关节，默认选择 | 同轴或同向直连，比例为 1 |
| `ac.FixedGear(ratio=8)` | 一个关节 | 轴转 8 rad 对应关节转 1 rad，轴力矩乘 8。负比值反向 |
| `ac.PointToPoint(a, b, zero_length=0.50)` | 两个安装点 | 位移为销距减零位，正力推开，负力拉近 |
| `ac.Tendon([a, guide, b], zero_length=0.80)` | 至少两个有序安装点 | 位移为零位减总长，缩短为正。正张力拉紧，负张力截为零 |
| `ac.Screw(lead=0.01)` | 一个移动关节 | 导程单位 m/转，允许反向。轴角和轴力矩到推力的换算系数均为 `2π/lead` |
| `ac.RackPinion(pitch_radius=0.02)` | 一个移动关节 | 分度圆半径单位 m，必须为正。换算系数为 `1/pitch_radius` |
| `ac.SliderCrank(crank=0.05, rod=0.20, phase=0)` | 一个转动关节 | 直线推杆驱动曲柄。长度单位 m，要求连杆长于曲柄。关节角加相位为 0 时伸出最长，死点处力矩为零 |
| `ac.Differential(left, right, ratio=4)` | 两个正方向一致的转动关节 | 理想开放差速器。输入轴角为两侧均值乘速比，各侧力矩为输入力矩乘速比的一半 |
| `ac.transmissions.Custom` | 自定义关节组合 | `ac.Transmission` 的别名。用户只实现自己的坐标关系和导数 |

单关节使用 `joint=`。差动器和安装点传动已指定连接对象，省略 `joint=`。关节路径要求同世界且存在相应驱动通道。安装点路径允许驱动被动关节。更一般的常系数耦合可用 `ac.FixedTransmission((left, right), (r1, r2))`。

## 可运行的最小示例

机械臂只给滑块注册关节驱动。理想推杆跨过动臂转轴，理想电机经丝杠推动滑块。这里的 `IdealMotor` 按连接的机械端口接受直线力或轴力矩。

```python
from math import pi
from pathlib import Path
from phymeo import actuation as ac, sim

builder = sim.ModelBuilder(gravity=(0, 0, 0))
arm = builder.add_urdf(Path(sim.__file__).with_name("arm.urdf"), actuated_joints=("slide",))
base = builder.lookup(arm, "link", "base")
boom = builder.lookup(arm, "link", "boom")
slide = builder.lookup(arm, "joint", "slide")

a = builder.add_site(body=base, position=(0.25, -0.80, 0.125))
b = builder.add_site(body=boom, position=(0.40, 0, 0))
lift = builder.add_actuator(
    model=ac.IdealMotor(),
    transmission=ac.PointToPoint(a, b, zero_length=0.50),
)
feed = builder.add_actuator(
    joint=slide,
    model=ac.IdealMotor(),
    transmission=ac.Screw(lead=0.01),
)

model = builder.finalize()
state, out, control = model.state(), model.state(), model.control()
control.set_actuator(lift, effort=5.0)              # N
control.set_actuator(feed, effort=2 * 0.01 / (2*pi))  # N·m

with sim.solvers.SolverArticulation(model) as solver:
    for actuator in model.actuators:
        actuator.step(state, out, control, dt=0.001)
    result = solver.step(state, out, control, dt=0.001)
    if result.status is not sim.StepStatus.ACCEPTED:
        raise RuntimeError(result.reason)
    print(out.actuator(lift).line.force_end)  # 约 (4, 3, 0) N
    print(out.drive_effort[1])               # 2 N
```

将推杆替换为压力输入模型，参见[完整示例](../../examples/newton_style/transmissions.py)。从仓库根目录执行 `python examples/newton_style/transmissions.py`。运行 100 步，每步 1 ms。首步压差 50 kPa，有效面积 1 cm²，得到 5 N 推力。初始力臂 0.24 m，动臂等效力矩 1.2 N·m。

## 换成直流电机

安装 TYX 后，可以把上面的 `feed` 注册和命令各替换一处。电机读取丝杠换算后的轴速，控制端发送占空比。

```text
feed = builder.add_actuator(
    joint=slide,
    model=ac.DCMotor(kt=0.02, resistance=2, supply_voltage=24),
    transmission=ac.Screw(lead=0.01),
)
# 在 finalize() 和 model.control() 后下发
control.set_actuator(feed, duty=0.05)
```

以滑块初速 0.01 m/s 为例，10 mm 导程对应电机每秒转一圈。占空比 5% 时，电流约 0.537 A，滑块推力约 6.75 N。占空比 10% 时，电流约 1.137 A，折算推力约 14.29 N，[示例 URDF](../../src/phymeo/sim/arm.urdf) 将关节驱动限制在 8 N。可用 `test_dc_motor_screw_back_emf_then_joint_limit` 复现这两个工况。

## 控制和读回

- 单关节常比传动搭配位置控制器时，`control.set_position(handle, q, velocity=...)` 使用关节侧单位。10 mm 导程的丝杠给定 5 mm，电机目标为 π rad。直接调用 `control.set_actuator` 时按模型或控制器的输入单位下发命令。
- `out.actuator(handle)` 返回已接受步的步首运动量和实际出力。安装点传动还提供 `line.length`、`line.points`、`line.directions` 和 `line.forces`。同一个导向点承受相邻两段的合力，`forces` 按安装点顺序排列。
- `drive_effort` 记录关节驱动通道。安装点载荷单独装配，避免被电机限幅截断。求解器支持范围和力矩计算见[安装点与两点传动](site-point-to-point.md)。

## 自定义关节关系

例如用一条周期变化的传动比描述非圆齿轮。声明为冻结配置，返回执行器坐标及对各关节的偏导数。下面的 `yaw` 需在自己的模型中注册为驱动关节。

```python
from dataclasses import dataclass
from math import cos, sin

@dataclass(frozen=True)
class NonCircularGear(ac.transmissions.Custom):
    def position_jacobian(self, q):
        angle, = q
        return angle + 0.1 * sin(angle), (1.0 + 0.1 * cos(angle),)

# gear = NonCircularGear((yaw,))
# motor = builder.add_actuator(model=ac.IdealMotor(), transmission=gear)
```

框架用同一行导数计算速度和反作用力，满足步首瞬时功率关系。以上内置传动均采用理想、无质量的几何模型，不生成齿轮或缸体的惯量、约束、碰撞与间隙。绳索以无摩擦直线段连接导向点，`zero_length` 只定义测量零位。松弛、弹性、滑轮包络和绳索接触需另行建模。传动采样和装配目前在 Host 完成。

[实现目录](../../src/phymeo/actuation/transmissions/) · [传动回归测试](../../tests/sim_v1/test_transmissions.py) · [执行器架构](actuation.md)
