# 两个变形体的占据与外边界首触

`phymeo.detect` 可以查询不同物体的四面体材料域。每个候选单元对分别报告实体交集和外表面交集，`result.solid_pairs` 再按世界和物体汇总。一个小物体完全位于较大物体内时，实体交叠自入步就存在，外表面仍可以有正间隙。四面体的内部、外部、边界和有向体积是独立的几何判定。[CGAL 四面体定义](https://doc.cgal.org/latest/Kernel_23/classCGAL_1_1Tetrahedron__3.html) · [Phymeo 实现](../../src/phymeo/geometry/_tetrahedral_solid.py)

```python
import phymeo as ph

outer = ph.CollisionKey(0, 2, 7)
inner = ph.CollisionKey(0, 5, 9)
model = ph.CollisionModel(tuple(
    ph.CollisionShape(key, "tetrahedron", (0, 1, 2, 3)) for key in (outer, inner)
))
paths = {
    outer: ph.CollisionMotion([[0, 0, 0], [2, 0, 0], [0, 2, 0], [0, 0, 2]]),
    inner: ph.CollisionMotion([
        [0.25, 0.25, 0.25], [0.5, 0.25, 0.25],
        [0.25, 0.5, 0.25], [0.25, 0.25, 0.5],
    ]),
}
with ph.CollisionWorkspace(model, "cuda") as work:
    result = ph.detect(model, paths, ph.CollisionPolicy(), work)
    body, = result.solid_pairs
    assert body.start.relation == "first_contains_second"
    assert body.start.volume_ratio == (1, 384)
    assert body.first_t == (0.0, 0.0) and body.boundary_first_t is None
    point = body.start.witness
    assert min(w for _, w in point.first_weights) > 0
    assert min(w for _, w in point.second_weights) > 0
```

## 输出和适用范围

| 输出 | 语义 |
| --- | --- |
| `body.start`、`body.end` | 在各自姿态区分分离、零体积相触、部分体积重叠、包含方向与两体重合。包含允许两边界相触。`volume_ratio` 是基于存储坐标的精确体积比值，`volume_m3` 是其浮点读数。正体积交集给出两侧的单元 ID、形状内四个稳定节点的权重以及共同内部点。 |
| `body.first_t` | 全部有效单元的填充材料域第一次相遇的时刻区间。初始重叠或相触返回零。 |
| `body.boundary_first_t` | 两个物体实际暴露的三角面第一次相交的时刻区间。在同一物体的相邻单元之间转移时，这个字段可以始终为空。 |
| `pair.solid.boundary` | 候选单元具有相对的外面时，保存起点和终点最近的外面、见证与首触取样。并列的最近面选择一个代表。可独立证明精确首触时刻时，另给出 `event_time_ratio` 与该时刻的 `event_witness`。 |
| `body.status` | 完整放行是 `ok`。屏蔽了部分单元对时返回 `partial`。塌陷、翻转、或已证实自身单元内部重叠返回 `invalid_geometry`。自身非共享边界在步内相遇而超出当前体网格合同，返回 `unresolved`。这些状态均不发布整物体包含结论。 |

每个单元的四个材料点各自沿仿射路径运动。单元间按四个半空间裁剪，取交多面体顶点的平均位置作共同材料见证，并由其各个边界多边形计算交体积。共面的重复边界在计体积前合并。整物体比较使用原单元体积和精确交体积。先检查同一体各单元在整步保持正向，且只在共同材料处邻接。反向共享面的两个正向单元由其面平面分开，其他可能相遇的同体单元还检查非共享特征的扫掠。这个验证不提供同体自接触响应。当前适用于无额外偏移的线性四面体与不同物体的查询。[状态分派](../../src/phymeo/geometry/collision_pipeline.py) · [结果类型](../../src/phymeo/geometry/collision_witness.py)

tyx 执行宽相和仿射点–面、边–边的时间候选。HOST 复核原坐标上的闭条件，计算交体积、材料权重和整物体关系。首触区间的宽度最多为归一化步长的 2⁻⁴⁰。没有可证明精确时刻的事件仍按区间返回，取样点保留当时的实际间隙。[点–面与边–边检测](../../src/phymeo/geometry/_triangle_pair_sweep.py) · [设备执行](../../src/phymeo/backends/tyx_collision.py)
