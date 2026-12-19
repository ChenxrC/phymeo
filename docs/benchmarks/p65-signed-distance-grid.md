# 规则格上的离散有符号距离

闭刚体网格可以在资产局部坐标中烘焙一次，供刚体点或柔性材料点批量查询。距离单位为米，内部负、外部正。每次查询给出三线性插值和它在选定格内的梯度。真实三角面、最近表面点和重心权重由独立几何查询给出。[规则格接口](../../src/phymeo/geometry/sdf_grid.py) · [闭网格与柔性面几何](p65-closed-mesh-cloth-triangle.md)

```python
import phymeo as ph

grid = ph.bake_mesh_sdf(
    mesh_shape, vertices_in_asset_m,
    shape_xyz=(33, 33, 17), origin_m=(-2.5, -2.5, -1.0),
    spacing_m=(0.15625, 0.15625, 0.125),
)
row, = grid.sample_world(
    [[2.0, 0.0, 0.0]], translation_m=(2.0, 0.0, 0.0),
    orientation_xyzw=(0.0, 0.0, 0.0, 1.0),
)
with ph.TyxSdfSampler(grid, mode="cuda", capacity=1024) as sampler:
    samples = sampler.sample_local(material_points_m)
```

也可用 `SignedDistanceGrid(values_zyx_m, origin_m=..., spacing_m=...)` 导入外部场。数组按 Z、Y、X 索引，原点为第一个节点在资产系的位置。位置、间距、`cell_xyz` 使用 X、Y、Z 顺序。节点落在内部格面时取正侧单元，最外节点取最后一个单元。有效行给 `status="valid"`、`distance_m` 及查询坐标系中的无量纲 `gradient`。梯度可为零，在折角处属于所选单元的一侧。域外返回 `outside_grid`。设置 `band_m` 时保存限幅值，只有八个节点的绝对值都严格小于带宽的单元才可用。其余返回 `outside_band` 并保留单元编号。

烘焙先对单连通分量、外向且无自交的闭合网格做一次拓扑验证，把输入浮点网格、资产原点和间距统一到同一整数尺度。面、边、点到每个节点的最小平方距离以整数比值比较。有符号一侧由每条 YZ 扫描线与实际面的交叉奇偶确定，射线作符号扰动处理共享边，边界节点直接为零。平方根的有理包围给出实际节点存储舍入界。当前 `CollisionShape` 接受 4 至 128 张三角面。规则格最多 4,194,304 个节点，烘焙另限 8,000,000 个潜在面–节点组合，批查询最多 262,144 点。[精确有限三角距离和符号](../../src/phymeo/geometry/_sdf_mesh_bake.py)

对已烘焙网格，真实有符号距离满足 1-Lipschitz。三线性权重的角点方差为 Σ hᵢ²uᵢ(1−uᵢ)，因此插值对真实距离的局部绝对误差至多半个体素对角线，加上节点、坐标定位及 HOST 数值求值误差。`geometry_error_bound_m` 适用于有效局部标量查询。输入的世界姿态按实际存储数值计算。外部导入的任意场没有该几何保证。TYX 的 `stats()` 另列 FP32 存储和标量计算余量，梯度仍是三线性场的导数。
