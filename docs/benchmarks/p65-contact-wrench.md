# 从已发布接触记录测量力与力矩

`measure_contact_wrench` 读取 CollisionLoadSystem 已发布帧的步初力，或明确传入的 SurfaceLoads 状态样本。直接传 CollisionLoadStep 时，用 `published_by=system` 确认它是当前已发布帧。外层事务内的候选帧可能已完成局部计算，传感器会拒绝把它作为已发布值。`measure_cloth_link_wrench` 从已接受 SceneStepResult 中读取选定物理子步的中点布–连杆力。结果包含来源、采样相位、实际参与形状对和站点侧数。中点样本还包含子步编号与实际步长。[传感器实现](../../src/phymeo/sensors/contact_wrench.py)

```python
from phymeo.sensors.contact_wrench import ContactSelector, measure_contact_wrench

pad = ContactSelector(world=0, body=10)        # 该刚体的全部注册形状
sheet = ContactSelector(world=0, body=20, shape=5)
sample = measure_contact_wrench(system, pad, counterparts=[sheet],
                                reference_world_m=(0, 0, 0.25),
                                sensor_to_world_xyzw=(0.5, 0.5, 0.5, 0.5))
force_n = sample.force_n
moment_nm = sample.torque_nm
```

## 选侧、作用点和单位

数字世界、本体及形状沿用 CollisionKey。也可将 CollisionKey 直接用作精确形状选择器。省略 shape 汇总所属本体，省略 counterparts 计入所有对方，显式空集合的合力为零。两个不同世界的形状不会互为对方。结构布的选择器使用布域名及可选的面 key，机器人使用 (域名, link 索引) 及可选的胶囊 key。例如 `ContactSelector(0, ("arm", 0), "beam")`。该单场景报告自身没有数值世界索引，调用者的 world 参数绑定其世界，传感器核对选择器与该绑定。

对每个入选站点，使用感测侧实际的世界力 F 及该侧实际施力点 p，累加 F 与 (p−r)×F，r 为给定世界参考点。切向力由 F 在该站点切平面的投影累加。最后将三个向量旋入指定传感器轴，XYZW 为传感器到世界的主动旋转。力与切向力单位为 N，力矩为 N·m。本体级测量若命中同一记录的两侧，会分别计入两侧各自的力和力臂。返回的力矩是记录中点力的合矩。独立的滚动摩擦偶矩需要另外的物理来源。

CollisionLoadSystem 的瞬时层力随状态在步初求值，结构布力在物理子步中点求值。传感器直接读取发布的牛顿值。只有在验证动量时才用每个真实子步的已知时长乘该步中点力取得冲量。[碰撞层发布](../../src/phymeo/solvers/collision_loads.py) · [布与连杆站点力](../../src/phymeo/solvers/cloth_link_contact.py)
