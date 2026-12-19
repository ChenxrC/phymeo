# 布面自碰撞中的材料邻接

`phymeo.detect` 可以区分同一布体上的合法邻接与异处自接触。两张非退化的零厚三角面可以共用顶点或边，每个顶点按自己的起点和终点作仿射运动。同体内同一材料节点的起点、终点必须一致，试算在发布前检查这一条件。[注册与分派](../../src/phymeo/geometry/collision_pipeline.py) · [材料接触实现](../../src/phymeo/geometry/_triangle_pair_sweep.py)

```python
import phymeo as ph

a, b = ph.CollisionKey(0, 1, 0), ph.CollisionKey(0, 1, 2)
model = ph.CollisionModel((
    ph.CollisionShape(a, "triangle", (0, 1, 2)),
    ph.CollisionShape(b, "triangle", (0, 3, 4)),
))
paths = {
    a: ph.CollisionMotion([[0, 0, 0], [2, 0, 0], [0, 2, 0]]),
    b: ph.CollisionMotion([[0, 0, 0], [1, 0.5, 0.5], [1, 0.5, -0.5]]),
}
with ph.CollisionWorkspace(model, "cuda") as work:
    pair, = ph.detect(model, paths, ph.CollisionPolicy(), work).pairs
    assert pair.status == "touching"
    assert pair.witness.first_point == (0.5, 0.25, 0.0)
    assert pair.witness.shared_material_points[0].point == (0.0, 0.0, 0.0)
```

## 如何读结果

| 情形 | 返回值 |
| --- | --- |
| 只有同一材料点或同一材料边重合 | 保留 `candidate=True`，返回 `adjacent/shared_material_only`。几何间隙为零，`shared_material_points` 给出合法交集的生成点，`intersection_points` 为空。全程只邻接时 `sweep.first_t` 为 `None`。 |
| 采样时刻存在不同材料地址相交 | 静态返回 `touching`。合法共享点与不同材料的交点分开列出，两组点的凸包给出实际几何交集。二者同时存在时，以全部生成点的均值给出一个远离共享特征的代表点及两侧权重。 |
| 步内先在别处碰到 | 返回 `hit` 和原归一化时间区间，宽度至多 2⁻⁴⁰。当入步已有异处交集时首触为零。入步只有合法共享点时，零几何间隙不会触发首触。 |
| 瞬时命中落在两个可表示时刻之间 | `sweep.witness` 记录 `sweep.witness_time` 的实际几何。若取样时只有合法邻接，`sweep.feature_witness` 另存该时刻两侧独立材料特征的最近点、权重和实测距离。它用于核对事件附近的两套材料地址。 |

材料身份由世界、物体、顶点 ID 和权重共同决定。比较发生在精确存储坐标导出的重心权重上，去除零权重后逐 ID 比对。不同物体复用同一个顶点号、或同一物体的两个不同顶点恰好处于同一世界位置，都保留为真实交点。显式排除、跨世界和掩码仍先执行。有厚度的面保留 `unsupported`，步内面退化的候选返回 `unresolved`。[公开见证类型](../../src/phymeo/geometry/collision_witness.py)
