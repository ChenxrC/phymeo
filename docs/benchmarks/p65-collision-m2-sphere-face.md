# 球对整张三角面的首次接触

`phymeo.detect` 可查询平移球和双侧零厚三角面的连续接触。三个材料顶点可以分别按各自的起点和终点作仿射运动。面内部、三条边和三个顶点都被检查，每个见证保留原顶点 ID 和对应权重。[球–面查询](../../src/phymeo/geometry/_sphere_triangle_sweep.py) · [公共记录](../../src/phymeo/geometry/collision_witness.py)

```python
import phymeo as ph

cloth = ph.CollisionKey(0, 1, 0)
ball = ph.CollisionKey(0, 2, 0)
model = ph.CollisionModel((
    ph.CollisionShape(cloth, "triangle", (7, 15, 31)),
    ph.CollisionShape(ball, "sphere", (19,), radius=0.25),
))
paths = {
    cloth: ph.CollisionMotion([[-2, -1, 0], [2, -1, 0], [0, 2, 0]]),
    ball: ph.CollisionMotion([[0, 0.5, 0.5]], [[0, 0.5, -0.5]]),
}
with ph.CollisionWorkspace(model, "cuda") as work:
    pair, = ph.detect(model, paths, ph.CollisionPolicy(), work).pairs
    assert pair.sweep.first_t == (0.25, 0.25)
    assert dict(pair.sweep.witness.first_weights) == {7: 0.25, 15: 0.25, 31: 0.5}
```

首触时间按当前步归一化，区间宽度至多 2⁻⁴⁰。见证的取样时刻在 `pair.sweep.witness_time`，步末间隙单独保存在 `pair.witness.gap_m`。初态已接触的返回时间为零。从另一侧接近或交换形状顺序时，法线按公开约定从第一侧指向第二侧。具有几何厚度的布面、球心转弧仍返回 `unsupported`。如果候选面在步内折叠为线或点，返回 `unresolved`，不发布首触。
