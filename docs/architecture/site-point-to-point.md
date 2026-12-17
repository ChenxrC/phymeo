# 安装点 Site 与两点传动 PointToPoint

[传动库](transmissions.md)提供现成的 `PointToPoint` 和 `Tendon`。下面用一根液压缸演示安装方式、步进和受力读回。

**核心决策**　一个 `Site` 表示刚体、连杆或世界上的固定坐标系。一个 `PointToPoint` 使用两个 Site 的原点定义一条可伸缩的作用线。执行器模型只接收轴向位移、速度和命令，只需返回一个有符号的轴向力。求解器负责把这对力作用在机械系统上。

| 实际安装 | 用户指定 | 运动反馈 | 机械输出 |
| --- | --- | --- | --- |
| 电机同轴驱动关节 | `joint=yaw`，可加 `FixedGear` | 轴角与角速度 | 关节力矩 |
| 缸筒和活塞杆已建成刚体并有滑动副 | `joint=slide` | 滑动副位移与速度 | 移动关节力 |
| 缸两端铰接在底座和动臂上，忽略缸体质量 | `transmission=PointToPoint(a, b)` | 两点间的长度与伸缩速度 | 两端等大反向的力 |

第三种安装保留原机构的转动关节。缸轴可以跨过多个关节，用户无需挑选其中某个关节或手算力臂。同一根缸只走一条施力路径。需要缸体惯量、碰撞、销轴载荷或行程硬限位时，显式建模缸筒、活塞杆和关节，并验证目标求解器的闭环约束能力。

## 1. 给用户的接口

### 挂接一根缸

用仓库的 [arm.urdf](../../src/phymeo/sim/arm.urdf) 演示。动臂转轴在底座坐标系的 `(0.25, -0.50, 0.125)`，方向为 +Z。A 固定在底座，B 随动臂转动。这里只给滑块保留驱动通道，动臂关节 `yaw` 为被动关节。

```python
from pathlib import Path
from phymeo import actuation as ac, sim

builder = sim.ModelBuilder(gravity=(0, 0, 0))
arm = builder.add_urdf(
    Path(sim.__file__).with_name("arm.urdf"),
    actuated_joints=("slide",),
)
base = builder.lookup(arm, "link", "base")
boom = builder.lookup(arm, "link", "boom")

a = builder.add_site(body=base, name="base_pin", position=(0.25, -0.80, 0.125))
b = builder.add_site(body=boom, name="boom_pin", position=(0.40, 0, 0))
```

`cylinder` 是任意具有直线机械端口的执行器模型。下面用**现有 API** 定义一个简化缸模型。这个模型用压力差、有效面积和黏性阻力验证接口，省略阀、泵和腔压状态。

```python
class PressureRam(ac.ExternalBackend):
    def evaluate(self, inputs, memory, dt):
        force = 1e-4 * inputs["dp"] - 1.0 * inputs["rod.v"]
        return ac.ExternalResult({"rod.f": force})

cylinder = ac.ExternalModel(
    type_id="demo.pressure_ram",
    mechanical_port=ac.TranslationalPort(),
    backend=PressureRam(),
    inputs={
        "pressure": ac.InputPort("dp", unit="Pa"),
        "position": ac.InputPort("rod.x", unit="m", source="motion"),
        "velocity": ac.InputPort("rod.v", unit="m/s", source="motion"),
    },
    outputs={"effort": ac.OutputPort("rod.f", unit="N")},
)
```

最后将模型与安装点绑定。两点传动自身已经指定安装位置，调用方省略 `joint=`。

```python
lift = builder.add_actuator(
    name="lift",
    model=cylinder,
    transmission=ac.PointToPoint(start=a, end=b, zero_length=0.50),
)
```

### 步进与读回

```python
model = builder.finalize()
before, after = model.state(), model.state()
control = model.control()
control.set_actuator(lift, pressure=50_000.0)

with sim.solvers.SolverArticulation(model) as solver:
    lift.step(before, after, control, dt=0.001)
    result = solver.step(before, after, control, dt=0.001)
    if result.status is not sim.StepStatus.ACCEPTED:
        raise RuntimeError(result.reason)

    # 这一步采用的步首几何和载荷
    sample = after.actuator(lift)
    print(sample.line.length, sample.position, sample.velocity, sample.effort)
    print(sample.line.force_start, sample.line.force_end)

    # 新姿态上的安装点，用于下一步或显示
    xyz, xyzw = sim.site_pose(model, after.snapshot(), b)
```

替换阀控模型时只需更改 `model=` 和命令端口。直线推杆可复用同一对安装点。若电机模型只输出旋转力矩，需要在模型中加入丝杠换算，或将 `Screw` 绑定到实际移动关节。当前不支持将 `Screw` 和 `PointToPoint` 串联。外部模型可使用 [FMI](actuator-models.md#运行-openmodelica-示例) 或 [MRDF](mrdf.md)。

## 2. 模块归属与依赖

```text
Simulation
├── ModelBuilder.add_site()      登记安装坐标系，返回 Site
├── Site                         不可变、带世界和注册身份的引用
├── Model.sites                   冻结的安装点表
├── site_pose / site_velocity    从已确认帧读取世界位姿与速度
└── 安装点运动学与点载荷          解析物理归属、点速度、受力位置

Actuation
├── Models                        直线模型继续使用 TranslationalPort
├── Transmissions
│   ├── Direct / FixedGear 等     关节路径
│   └── PointToPoint / Tendon     直线段几何、正负约定和受力分配
├── ActuationPlan                 编译引用，按世界采样和生成候选载荷
└── Actuator.step                 计算安装点受力并写入 control.site_f

Solvers
└── 机械载荷适配                   每个作用端选用广义力或刚体力与力矩
```

- **Simulation** 拥有安装点。传动、传感器、IK 和可视化可引用同一个点。新增 Site 不增加任何质量、碰撞形状、自由度、约束或驱动通道。
- **Actuation** 只描述两端相对运动与轴向出力。液压参数、摩擦、行程缓冲和阀控留在模型中。传动无积分状态。安装点的局部朝向可供传感器使用，缸轴方向只由两点位置决定。
- **求解器** 只消费机械载荷。它无需识别电机、液压缸或外部模型的变量名。执行器计算后端和机械求解器分别校验能力。

### Site 的登记与解析

```text
builder.add_site(
    *, body, position=(0, 0, 0), rotation_xyzw=(0, 0, 0, 1),
    name=None, world=None,
) -> Site
```

| `body` | 坐标含义 | 解析规则 |
| --- | --- | --- |
| `builder.lookup(asset, "link", name)` | 导入文件中的原始连杆局部坐标 | 经原始连杆到物理刚体的固定变换解析。根连杆和已合并固定连杆均有效 |
| `builder.add_body(...)` 返回的句柄 | 独立刚体局部坐标 | 允许先登记、后补形状。质量和质心在冻结时解析 |
| 显式 `None` | 指定世界的固定坐标 | 默认使用 `builder.world_key`，速度为零，保留反力用于读回 |

位置单位 m，旋转为将 Site 坐标变到宿主坐标的单位 XYZW 四元数。宿主为刚体时自动推断世界，显式提供的世界必须一致。多连杆资产需要明确选择连杆。禁止将关节、碰撞体或裸后端下标当作宿主。

`Site` 按 builder 登记身份校验。同一世界的安装点名称唯一，省略时自动生成。冻结后可用 `model.site(name, world=...)` 查回。多世界显式指定世界。每个资产副本分别调用 `add_site()`，导入器不会自动为其创建这些引用。

[安装点解析](../../src/phymeo/sim/_sites.py)使用原始连杆的局部坐标，处理固定连杆合并和资产放置。固定在资产根部的点随资产放置，固定在世界的点使用世界坐标。原有传感器入口保留。

## 3. 两点传动的力学约定

`PointToPoint(start, end, zero_length=0.0)` 绑定同一世界的两个 Site。默认向模型提供两销中心的绝对距离。若模型以完全缩回时为零位，将该时的安装距传给 `zero_length`。单位为 m，必须有限且非负。位移允许为负，行程极限由具体模型定义。

设 A、B 为两点世界位置，分离向量从 A 指向 B，`u` 为系统广义速度。以下量全取自同一步首帧。

```text
d = pB - pA                       L = ‖d‖
n = d / L                         x = L - zero_length
vA = vC_A + ωA × (pA - cA)        vB = vC_B + ωB × (pB - cB)
xdot = n · (vB - vA)
```

`c` 是质心，`vC` 是质心速度。若后端提供原点速度，则速度与偏移都改用该原点。固定端的速度取零。不可只用质心平移速度，也不可用相邻帧位置差代替瞬时速度。

**正力推开，负力拉近。** 模型返回限幅后的轴向力 `F`，单位 N。两端都记录各自受到的力。

```text
FA = -F n                         FB = +F n
τA = (pA - cA) × FA               τB = (pB - cB) × FB
```

对关节系统，令 `vA = JA u`、`vB = JB u`，两者的列均对齐该世界的速度布局。世界固定端对应零矩阵。不同资产的局部列先映射到各自的速度切片。

```text
G = nᵀ (JB - JA)                  xdot = G u
τ = Gᵀ F = JAᵀ FA + JBᵀ FB
τ · u = FA · vA + FB · vB = F xdot
```

广义力按速度布局 V 装配。同属一个自由度的贡献相加。上式约束步首瞬时功率，显式时间积分仍有离散误差。

### 不能混淆的两种退化

- **长度接近零**。若某段 `L <= 1e-8 m`，方向无定义。初始化和步首采样会拒绝该几何，在调用外部模型前报告驱动器、世界、两端名称和长度。
- **机构死点**。当 `L > ε` 而 `G = 0`，保留轴向力和支承处受力，广义力为零。越过死点时力矩可自然反向。不要除以力臂，也不要人为设置最小力矩。

交换 A 与 B 后，方向翻转且两端角色互换。长度、伸缩速度、轴向力和每个物理宿主收到的力都不变。若外部模型规定拉力为正，在端口适配层统一处理功率共轭量的符号。

## 4. 载荷装配与提交

1. `builder.add_site()` 返回安装点引用。`finalize()` 解析每个点的宿主、局部变换和速度索引，拒绝跨世界、同一物理刚体内的两端、双静态端以及旋转端口。
2. [ActuationPlan](../../src/phymeo/actuation/system.py) 在步首用同一帧计算各点的位置和速度。控制器和模型收到标量运动反馈，给出候选出力。
3. [点传动](../../src/phymeo/actuation/transmissions/point_to_point.py) 把轴向力分到各安装点。通过点雅可比转置将点力累加到独立的广义力向量。该向量通过 `control.site_f` 交给求解器，绕开关节驱动限幅。不要再手工加入同一份外力。
4. 步接受后，读取 `state.actuator(handle).line` 的步首长度、各点世界坐标、方向和作用力。新姿态使用 `sim.site_pose` 和 `sim.site_velocity` 查询。拒步重试时重新计算本步载荷。
5. `SolverPhyCore.observe_joint_effort(state, joint)` 分开报告 `drive`、`site` 和 `external`。`state.drive_effort` 只反映驱动通道。世界端无速度自由度，其反力可从 `line` 读取。

## 5. 支持范围与回归

| 装配方式 | 当前路径 | 检查重点 |
| --- | --- | --- |
| 固定基 URDF | `SolverArticulation` 的 Host 机器人路径，或 `SolverPhyCore` | 被动关节、偏置基座、固定连杆折叠、死点及独立用户外载荷 |
| 独立刚体 | `RigidHostSolver` 使用内部接触 | 质心偏置、两端线动量与角动量、导向点合力 |
| 世界固定端 | `body=None` 与上述任一动态端配对 | 固定点速度为零，保留反力 |

传动几何和载荷装配在 Host 运行。机械积分可以走支持的 TYX 路径。浮动基机器人、刚柔混合、跨求解器装配、独立刚体的外部接触包和 `SolverHostWorlds` 的分世界提交尚未接入安装点载荷。下列测试覆盖已接入路径。

```shell
python -m pytest -q tests/sim_v1/test_transmissions.py
```

## 6. 手工对照实验

以下为接入传动库前的独立验证。手工调用点雅可比和外载荷接口，作为自动装配的对照基准。

**可手算的基准。** 取转轴 O 为原点，A 为 `(0, −0.30, 0)`，B 为 `(0.40 cos θ, 0.40 sin θ, 0)`，长度单位 m。忽略重力。则 `L² = 0.25 + 0.24 sin θ`，有符号力臂 `dL/dθ = 0.12 cos θ / L`。

| 动臂角度 | 长度 m | 有符号力臂 m | 推力 5 N 时力矩 N·m |
| --- | ---: | ---: | ---: |
| 0 | 0.500000 | 0.240000 | 1.200000 |
| π/2 | 0.700000 | 0 | 0 |
| 1.8 rad | 0.695502 | −0.039201 | −0.196004 |

**运动学检查。** 在仓库机械臂上，采用随机种子 `20261215`，在世界到动臂、动臂到工具、世界到工具三组连接上各采样 100 组。用 `h = 1e-6 s` 对长度做中心差分。FP64 下伸缩速度最大绝对差为 `1.42e-10 m/s` 以内，端点功率与广义功率最大绝对差小于 `4e-15 W`。交换两端的广义力结果一致。

**被动关节检查。** 使用 `SolverPhyCore` 的 TYX CUDA 路径，步长 1 ms，仅给 `slide` 注册驱动。初始角度和速度为零，压力差 50 kPa，有效面积 1 cm²，阻尼 1 N·s/m。手工用 `control.set_external_joint_effort(yaw, ...)` 提交投影值，得到以下两步结果。

| 步 | 步首缸速 m/s | 轴向力 N | 电机驱动力矩 N·m | 等效外载荷 N·m | 步末角速度 rad/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 0 | 5.000000 | 0 | 1.200000 | 0.00443931 |
| 2 | 0.00106543 | 4.998935 | 0 | 1.199742 | 0.00887766 |

在这组手工实验中，力矩计入 `external`。用 `PointToPoint` 绑定后，该项进入 `site`，可另行叠加用户外载荷。详见[被动关节与独立外载荷测试](../../tests/sim_v1/test_transmissions.py)。
