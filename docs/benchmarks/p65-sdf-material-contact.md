# 已登记刚体距离场与柔性材料的离散查询

`sample_sdf_contacts` 观察一个刚体场在给定姿态下与粒子、带半径粒子、有限零厚三角面的关系。它在同一批输入中按世界、碰撞掩码和排除表筛选材料，保留每个形状及原材料节点的 ID。下例可在仿真步的当前状态读取场观测。[公共接口](../../src/phymeo/geometry/sdf_material.py)

```python
field = ph.SdfFieldPose.bake(
    rigid_mesh, vertices_local_m, shape_xyz=(33, 33, 17),
    origin_m=(-2.5, -2.5, -1), spacing_m=(0.15625, 0.15625, 0.125),
)
with ph.TyxSdfSampler(field.grid, mode="cuda", capacity=1024) as sampler:
    pose = field.at_pose(translation_m=body_position_m, orientation_xyzw=body_quaternion)
    batch = ph.sample_sdf_contacts(
        model, pose, {cloth_face.key: cloth_face_world_m, bead.key: bead_center_world_m},
        rigid_vertices_world_m=rigid_mesh_world_m, sampler=sampler,
    )
```

每张三角面的输入顶点次序沿用其注册的 `vertex_ids`。每个样本同时保存局部及世界位置、材料重心权重、所在格、场值、半径修正后的间隙，以及可得的局部/世界梯度。梯度非零时，`projected_surface_estimate_world_m` 给出沿梯度的一阶零值面估计。刚体实际三角面号和材料权重由闭体几何查询提供。输入是单时刻顶点，时间轨迹需要另行查询。[闭体与整布面](p65-closed-mesh-cloth-triangle.md) · [规则格及精度界](p65-signed-distance-grid.md)

### 整面判据

HOST 在材料重心坐标中把三角面与实际相交的格单元裁剪，处理公用格界、点及线段。每个单元的三线性多项式限制到三角域后总次数至多为三。十个三次 Bernstein 系数的最小值给出整个小三角域的下界，必要时继续细分。已访问的真实材料点给出最小间隙的上界。一个材料点间隙不大于零即可确认场接触。只有所需区域均在有效格内、完整覆盖域的下界严格大于零时，整面才为 `clear`。当覆盖不全时，上界仍可确认局部命中，下界留空。[单元裁剪与完整界](../../src/phymeo/geometry/_sdf_material_triangle.py)
