# 四面体外表面的碰撞检测

同一组四面体单元可以供刚球和布面查询。`CollisionKey(world, body, shape)` 的 `shape` 是原单元的稳定 ID，四个材料节点按正向绕序登记。构建工作区时，同一世界、同一物体内的单元按三节点身份配对，反向的双方共有面消去，单侧面按原单元向外定向。节点或单元重排保留稳定 ID 即可。不同世界或不同物体可以复用这些 ID。单元的碰撞掩码与排除表只筛选查询对象，不改变体网格的外表面。此处采用“仅一个三维单元使用的面属于边界”的拓扑判据，并保留每个面的原单元归属。[VTK 外表面与原单元 ID](https://vtk.org/doc/nightly/html/classvtkDataSetSurfaceFilter.html) · [实现](../../src/phymeo/geometry/_tetrahedral_surface.py)

```python
import phymeo as ph

cell, ball = ph.CollisionKey(0, 0, 7), ph.CollisionKey(0, 1, 0)
model = ph.CollisionModel((
    ph.CollisionShape(cell, "tetrahedron", (0, 1, 2, 3)),
    ph.CollisionShape(ball, "sphere", (0,), 0.125),
))
paths = {
    cell: ph.CollisionMotion([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]]),
    ball: ph.CollisionMotion([[-0.25, 0.25, 0.25]], [[0, 0.25, 0.25]]),
}
with ph.CollisionWorkspace(model, "cuda") as work:
    outward = work.exterior_faces[cell]
    pair, = ph.detect(model, paths, ph.CollisionPolicy(), work).pairs
    assert pair.sweep.first_t == (0.5, 0.5)
    face, = [f for f in pair.facets if f.sweep.first_t is not None]
    weights = dict(face.sweep.witness.first_weights)
    assert weights == {0: 0.5, 1: 0.0, 2: 0.25, 3: 0.25}
```

## 范围与结果

- **球–软体。** 支持静止或平移的球，以及节点各自仿射运动的正向四面体。查询覆盖外面的内部、边和顶点。球在体内而未碰到边界时，窄相返回 `surface_clear`。若确实由包围盒排除则返回 `separated/aabb`。消费者需另行查询实体占据才能判断完全包含。
- **布–软体。** 异体零厚、非退化布面允许任意仿射顶点运动。正厚布面使用完整三角棱柱。当前支持整个步长内派生法线方向恒定、且单位法线可由有理数精确表示的情形，包括法线 (3/5, 4/5, 0) 的倾斜面。查询保留两张帽面和三张侧壁，并裁剪四面体外面与整个厚度层的交集。布的材料地址由三角形权重和有符号高度 `first_height_m` 或 `second_height_m` 构成。相交区域严格位于层内时，高度也可以严格介于上下表面之间。
- **首次接触与末态。** 每个原形状对返回 `facets`，每张外面保留定向节点、末态见证和扫掠结果。两侧权重随配对顺序互换。四面体侧始终包含四个原材料节点，对面节点权重为零。最早事件、后续面命中和末态可独立读取。可证明精确时刻的共面事件另外提供 `event_time_ratio` 和 `event_witness`。普通 `sweep.witness` 对应时间区间中的实际采样时刻。[公开见证类型](../../src/phymeo/geometry/collision_witness.py)
- **失效处理。** 重复单元、同向共面或三重共面在创建工作区时拒绝。候选体任一单元在步内失去严格正向体积时返回 `unresolved`，包括两端正向而中途塌陷的路径。改变方向或超出当前数域的厚布法线返回 `unsupported`。此接口只查询一致的四面体网格外表面，不证明任意网格的全局嵌入。实体占据见[闭合体查询](p65-collision-m2-closed-volumes.md)。
- **后端分工。** tyx 在选定的 interpret 或 CUDA 后端执行宽相及球–面、点–面、边–边的首次事件候选。HOST 从原始坐标复核时间和材料权重，裁剪并汇总各张外面的结果。静态汇总用窄相的原始有符号量分类，发布的浮点距离可以舍入到零。[分派入口](../../src/phymeo/geometry/collision_pipeline.py) · [tyx 批处理](../../src/phymeo/backends/tyx_collision.py)
