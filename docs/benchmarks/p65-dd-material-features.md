# 柔性三角网格的材料特征查询

`ph.query_deformable_features` 对同一时刻登记的零厚三角面，返回搜索距离内的全部顶点–面和唯一无向边–边材料对。普通 `ph.detect` 仍可用于整面最近距离和面片对载荷。这个独立入口适于需要逐原语计数、材料地址或两侧实际位置的调用者。[材料特征接口](../../src/phymeo/geometry/deformable_features.py)

```python
with ph.CollisionWorkspace(model, "cuda") as work:
    frame = ph.query_deformable_features(
        model, current_face_poses, work,
        search_distance_m=3/32, contact_distance_m=1/16,
        topology_rings=2, feature_capacity=32768,
    )
```

每个节点由 `(world, body, material_id)` 寻址。VT 的第一侧是顶点，第二侧是材料三角面。EE 的每组端点和两条边均按材料地址排序。一个共享边特征只返回一行，`support_face_pairs` 列出允许它出现的注册面组合。最近点对 `closest` 保存两侧世界坐标与材料权重。平行边有一段最近点时返回两个极端点，两侧必须使用同一个插值参数。在严格不到搜索阈值时才保留。`inside_force_distance` 另按作用阈值判别。距离为零时没有分离法向，`force_eligible` 为假。该入口返回离散几何观测。

每个已注册三角面在同一世界、同一体内连接其材料顶点。环数 1 排除自关联顶点和共端边，环数 2 再排除一条材料边邻居，之后每个环数增加一步图距离。相同材料节点的位置发生冲突、重复材料面、第三张面接到同一材料边、三点共线均有显式失败。超过原语候选预算时给出已知候选数下界。若所有原语已核验但输出容量不足，返回实际需要的条数与空列表。[几何与容量示例](../../tests/collision/test_deformable_features.py)
