# 同一世界内的多动态球接触与承重

`TyxSphereIslandBatch` 支持同一世界内 1–8 颗有限质量、有限半径的球相互碰撞，并可登记一个固定水平面。物体 ID 允许在其他世界重用。[公共入口](../../src/phymeo/backends/tyx_sphere_island.py) · [两引擎实际状态和原生接触读数](../../scripts/observe_sphere_islands.py)

```python
from phymeo import FreeSphere
from phymeo.backends.tyx_sphere_island import SphereIslandWorld, TyxSphereIslandBatch

world = SphereIslandWorld((
    (4, FreeSphere(1, 0.3125, (0, 0, 0), (1.2, 1.6, 0), (0, 0, 0))),
    (81, FreeSphere(3, 0.3125, (0.375, 0.5, 0), gravity=(0, 0, 0))),
), restitution=0.5)
with TyxSphereIslandBatch([(17, world)], "cuda") as batch:
    first = batch.step(1 / 128)[17]
    assert first.accepted
    contact = first.contacts[0]
    print(contact.world, contact.first, contact.second, contact.normal_impulse_n_s)
```

## 几何、求解与发布

每批最多 128 个世界。每个世界按局部 ID 建立全部无向球对，以及每个球与所选地面的槽位。球数为 B 时，球对槽数为 B(B−1)/2，有地面另加 B。每次调用重新计算活跃接触。HOST 装入完整现态和可选的单步外力。设备预测各球运动，处理每个本地对的几何，按逆质量校正位置，并对真实校正后法向执行非负的耦合冲量迭代。不同世界可并行，每个世界内部按固定顺序处理共享物体的行。几何、位置、冲量和速度均在所选 TYX 后端求出。[设备约束核](../../src/phymeo/backends/_tyx_sphere_island_kernels.py) · [工作区与同步](../../src/phymeo/backends/_sphere_island_device.py)

位置校正针对自由预测姿态的局部支撑面。其余物体的位移可使另一行进入接触。HOST 在最终候选坐标上独立扫描所有真实表面，检查球面间隙、单位法向、互补残差、逐球动量以及接触对动能的影响。位置与速度容差分别为 10 μm 与 20 μm/s。已接受行分别给出初始间隙、自由预测间隙、实际末态间隙、A→B 法向及两侧材料表面点。对动态球 A/B，法向冲量分别为 −Jn 和 +Jn。固定面为第一侧，ID 为 `None`。默认 96 次扫描，可选 1–128 次。所有接触无摩擦，法向经过球心。只有超过本步两倍外部法向相对速度变化的迎面速度才触发指定的恢复系数。

容量不足会返回真实所需行数并保留那个世界的旧状态。同心无唯一法向，或相对自由线段提示中途穿越而末态接触不能覆盖过程时，返回具体局部对、最近线段分数和间隙，接触数标为未知。迭代未达容差、位移后变成分离的接触图、超出被动能量预算的多体恢复解也会明确拒绝。一例三球以 (2, 0, 0.5) m/s 并列运动，两个局部恢复目标会令系统额外获得 0.25 J，原状态因此保留。该步为有限离散求解，未给出连续首触时间。设备晚读回故障使全批保持上次发布，下次调用重新建工作区。局部 `reset([world_id])` 只恢复选定世界。非零间隙与正冲量分别保留其数值，`contacts` 中几何闭合行可有零载荷。[容量、潜在穿越、材料、能量与恢复试片](../../tests/scale/test_sphere_island.py)
