# 凸刚体的接触区域与连续区间

`phymeo.detect` 可以从两个无序顶点集构造实心凸包，查询静止或平移中的刚体。输入给出顶点的稳定材料 ID 和位置，检测器自行提取外面与真实棱边、选择支撑方向、裁剪接触区域。一个步长内可以同时取得开始接触和最后接触的时刻，即使两个端点都分离。[凸包构造](../../src/phymeo/geometry/_convex_hull.py) · [碰撞与区域](../../src/phymeo/geometry/_convex_contact.py)

```python
from itertools import product
import numpy as np
import phymeo as ph

a, b = ph.CollisionKey(0, 1, 0), ph.CollisionKey(0, 2, 0)
box = np.array(list(product((-0.5, 0.5), repeat=3)))
upper = box + [0, 0, 1]
model = ph.CollisionModel(tuple(ph.CollisionShape(k, "hull", tuple(range(8))) for k in (a, b)))
paths = {
    a: ph.CollisionMotion(box),
    b: ph.CollisionMotion(upper, upper + [1.25, 0, 0]),
}
with ph.CollisionWorkspace(model, "cuda") as work:
    pair, = ph.detect(model, paths, ph.CollisionPolicy(), work).pairs
    trace = pair.convex
    assert trace.start.patches[0].area_m2 == 1.0
    assert trace.last_time_ratio == (4, 5)
    final_face = next(p for p in trace.last.patches if p.normal == (0, 0, 1))
    assert final_face.dimension == 1 and len(final_face.points) == 2
    assert trace.end.relation == "separated"
```

## 读取结果

- `pair.convex.start` 和 `end` 是入步及末态。`first_time_ratio`、`last_time_ratio` 是闭接触区间与 [0, 1] 的交集端点，以原始存储坐标导出的有理数表示。对应的 `first`、`last` 保存这两个精确时刻的区域。整步分离时四个字段均为空。当接触延续到步末，最后时刻为 1。已有 `pair.sweep.first_t` 仍提供宽度至多 2⁻⁴⁰ 的区间，`sweep.witness` 保留实际可表示的取样姿态。[结果类型](../../src/phymeo/geometry/collision_witness.py)
- 每个 `patch` 给出法线、两侧支撑特征的极端材料 ID、区域维数、面积及全部角点。点、线、面的维数分别为 0、1、2。每个角点含两侧世界坐标和权重，可用原节点重建。面内点采用由稳定材料 ID 确定的扇形剖分。点云重排、附加内部点和共面非极端点均不改变这些控制的结果。
- 分离时区域为空，间隙是两个有限凸体的欧氏最近距离，包括沿对角方向分开时。接触余量只影响宽相候选。相触时区域是两个支撑特征的真实交集。有多个并列最优检测轴时分别保留区域，代表见证的法线为空。发生体积重叠时，负间隙给出最短平移脱离深度，区域记录移动前双方的支撑点，二者的法向距离等于该深度。输出不表示交叠体积或接触力。
- 此路径支持三维满维凸包、零形状偏移和固定姿态平移。共面或重复位置输入返回 `invalid_geometry`。每凸包最多 64 个输入点，每对最多 4096 条不同无向检测轴，超限返回 `unresolved`。旋转凸包和圆角偏移候选保留 `unsupported`。
