# 闭刚体网格与整张柔性三角面

一张斜三角形的三个节点都在立方体外，三条布边也绕过了立方体，布面仍有 **1/8** 位于实体内部。公共 `ph.detect` 返回 `RD / overlap`，在八张实际网格三角面上给出八段截线，各端点均有刚、柔双方的材料权重。相反，三个节点分别在凹 U 的实心臂内时，连接它们的布面也只有 **1/3** 在实体内，其余 **2/3** 横跨空槽。[示例几何](../../tests/reference_newton/rd/mesh_triangle_cases.json) · [调用示例](../../tests/collision/test_mesh_triangle.py)

`row.mesh_triangle.end` 给出 `relation`、非负 `boundary_gap_m` 和三个互不重叠的面积分数 `inside_fraction`、`boundary_fraction` 与 `outside_fraction`。`boundary` 按原刚体网格面 ID 保存实际交点、线段或共面多边形。有边界净距时，`closest` 保存所有并列面及各自最近点集。严格包含有正的边界净距，对应普通见证的 gap 取其负值。穿过实体时，边界见证的 gap 为零，正的内部面积指出穿越。零厚三角面从两侧均可接触网格。非零表面偏移、非零角速度的转弧与路径退化有显式状态。[静态截面与连续接口](../../src/phymeo/geometry/_mesh_triangle.py)
