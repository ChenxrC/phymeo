# 两张独立布面的首次接触

`phymeo.detect` 支持不同物体上的两张双侧、零厚三角面。每个顶点可以独立作仿射运动。静态查询返回最近点、实际交集和两侧材料权重。扫掠查询还返回首次接触时间区间，与步末间隙分开保存。同一物体的情形见[材料邻接](p65-collision-m2-cloth-adjacency.md)。有限厚度仍有独立支持范围。[实现](../../src/phymeo/geometry/_triangle_pair_sweep.py) · [公开几何记录](../../src/phymeo/geometry/collision_witness.py)

```python
import phymeo as ph

a, b = ph.CollisionKey(0, 1, 0), ph.CollisionKey(0, 2, 0)
model = ph.CollisionModel((
    ph.CollisionShape(a, "triangle", (11, 7, 3)),
    ph.CollisionShape(b, "triangle", (31, 41, 53)),
))
paths = {
    a: ph.CollisionMotion([[-1, 0, 0], [1, 0, 0], [0, 0, -0.25]]),
    b: ph.CollisionMotion(
        [[0, -1, 0.5], [0, 1, 0.5], [0, 0, 1.5]],
        [[0, -1, -1.5], [0, 1, -1.5], [0, 0, -0.5]],
    ),
}
with ph.CollisionWorkspace(model, "cuda") as workspace:
    row, = ph.detect(model, paths, ph.CollisionPolicy(), workspace).pairs
    assert row.sweep.first_t == (0.25, 0.25)
    point, = row.sweep.witness.intersection_points
    assert point.point == (0.0, 0.0, 0.0)
    assert dict(point.first_weights) == {11: 0.5, 7: 0.5, 3: 0.0}
    assert dict(point.second_weights) == {31: 0.5, 41: 0.5, 53: 0.0}
```

- **首触和取样。** 首触区间宽度至多 2⁻⁴⁰ 个归一化步。事件见证对应 `sweep.witness_time`，`row.witness` 对应步末。瞬时擦碰落在两个可表示时刻之间时，区间可以证实命中，而取样时刻的 `intersection_points` 可以为空。
- **零厚交集。** 两张面相交时间隙为零，法线不唯一。每个 `MaterialContactPoint` 独立携带世界点和两侧的材料权重，物体与形状身份来自 `CollisionPair`。记录按材料地址排序，这些点的凸包是取样时刻的三角交集，可为点、线段或共面区域。若原输入的某张面在闭合步内退化，命中的候选返回 `unresolved`。
- **入步已经相交。** 独立检查边穿过对方面内部的交点。初态横穿即使没有顶点落在对面、也没有边与边相碰，仍返回首触 `(0, 0)`。共面交集保留落入另一面的顶点和边界之间的交点。
