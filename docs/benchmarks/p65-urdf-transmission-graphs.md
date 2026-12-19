# 多行 URDF 机械联动

普通机械联动装载器 `load_mimic_urdf` 可以读取多条标量约束。一个驱动可带多个从动轴。从动轴也可继续驱动其他轴。每条原始约束都是同种关节类型、有限非零倍率的 `q_f = a q_d + b`。每个从动轴恰有一个直接驱动。没有上游的轴依照物理树顺序构成独立命令向量。缺失关节、多个上游、环、不匹配的关节类型及空的可动区间均具名拒绝。

装载时按机械图而非 XML 声明次序传播每条物理轴相对于源驱动的倍率和位移。位置限和速度限从所有后代逆映射到相应源轴后取交集。动力学沿用完整原树的每个连杆、质量、惯量与受力，独立质量为 `Pᵀ M P`。原始约束矩阵 `asset.constraint_rows` 与原关节列对应，`asset.matrix` 表示完整关节到独立命令之间的速度映射。

```python
from phymeo.builders.mimic_urdf import load_mimic_urdf

gearing = load_mimic_urdf(path)
step = gearing.step(independent_state, effort=motor_efforts, external=full_body_loads, dt_s=h)
for row in step.loads.row_forces:
    print(row.driver, row.follower, row.driver_effort, row.follower_effort, row.constraint_power_W)
```

每条约束的乘子是其对从动轴的作用力。同一条约束对驱动轴的作用力为 `−a λ`。一个既是从动又是下游驱动的中间轴会收到多行的贡献，因此它的总反力通常不同于其上游一行的乘子。求解先由原树的实际加速度与载荷得到全部物理轴的平衡余量，再从机械图叶片反推每个原始乘子。以 `Cᵀ λ` 重建并校验整树广义反力。单条关系仍可使用原有的 `multiplier_force` 标量。多条时该字段为 `None`，可按 `row_forces` 中的驱动和从动名称读取。
