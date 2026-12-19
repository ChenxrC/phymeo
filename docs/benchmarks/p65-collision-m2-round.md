# 球、胶囊与移动半空间的首触

公共查询 `phymeo.detect` 可计算球–球、球–胶囊、胶囊–胶囊，以及球或胶囊–无限半空间的静态间隙和直线平移首触。两侧都可以运动。平面由一个材料锚点和非零法向定义，正法向指向允许的一侧，平移时法向固定。有限板的边缘、背面以及转动胶囊的扫掠分别留在 RD03 和 RR04。[运动输入](../../src/phymeo/constraints/collision_shapes.py) · [公开结果](../../src/phymeo/geometry/collision_witness.py)

```python
import phymeo as ph

floor = ph.CollisionKey(0, 1, 0)
ball = ph.CollisionKey(0, 2, 0)
model = ph.CollisionModel((
    ph.CollisionShape(floor, "plane", (19,), normal=(0, 0, 1)),
    ph.CollisionShape(ball, "sphere", (7,), radius=0.1),
))
paths = {
    floor: ph.CollisionMotion([[0, 0, 0]]),
    ball: ph.CollisionMotion([[0, 0, 0.3]], [[0, 0, -0.1]]),
}
with ph.CollisionWorkspace(model, "cuda") as work:
    pair, = ph.detect(model, paths, ph.CollisionPolicy(), work).pairs
    assert pair.status == "hit"
    first_contact = pair.sweep.first_t  # 步内归一化时间，约 0.5
    end_gap = pair.witness.gap_m        # 末态约 −0.2 m
```

- **运动查询。** `sweep.first_t` 是闭合的首次接触时间区间，最大宽度为 2⁻⁴⁰ 个归一化步。初态已经接触时返回 `(0, 0)`。进入窄相后全程分离时返回 `None`。事件附近的几何在 `sweep.witness`，对应的实际取样时刻在 `sweep.witness_time`。步末另有 `pair.witness`，因此两端都分离的穿越仍能报告首触。
- **材料见证。** 球和胶囊保留原形状键与材料权重。两个非零胶囊轴平行时，`axis_parameter_span` 保存所有最近轴参数对所在线段的两个端点。反向轴保留参数配对。轴重合时可报告负间隙且法线不唯一。平面侧的世界点由锚点与切向位移 `first_offset` 或 `second_offset` 重建。
- **筛选与后端。** 无限半空间在结果中没有有限 AABB。世界、同体、掩码和显式排除仍先执行。半空间通过过滤后保守入选，即使远离锚点也能检测。检测余量影响候选，物理首触按原半径计算。超容量查询在窄相启动前返回，并保留上次成功结果。
