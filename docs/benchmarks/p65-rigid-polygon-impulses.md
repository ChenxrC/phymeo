# 有限刚体接触面的多点冲量

普通 HOST `ph.detect` 发布的静态凸包接触若恰有一个正面积多边形，可将全部裁剪角点交给 `ph.solve_witness_impulses` 或 `ph.step_floating_contacts`。顶点次序取自 `pair.convex.end.patches[0].points`。以下构造假定两端已用各自局部材料坐标在同一时刻登记点端口。

```python
patch = pair.convex.end.patches[0]
rows = [
    (pair, {pair.first: ("jaw", i), pair.second: ("box", i)}, i)
    for i in range(len(patch.points))
]
result = ph.solve_witness_impulses(
    ports, rows, [0.5] * len(rows), [0.35] * len(rows), local_vertices=registered_body_vertices
)
```

每个提交角必须在两端实际姿态上共点。每对凸包在一个共同原点坐标系内重新检测一次。新的完整多边形必须具有相同的两组支撑材料 ID 和相同顶点数。各实际端口点要和新多边形形成一一映射，法向与两侧原始材料权重重建的位置也要匹配。可乱序提交。遗漏、重复、拓扑或材料变化、同一形状切换到不同实体都会在发布前被拒绝。已脱离时按当前结果提交空接触行。
