# 碰撞检测的形状配对与适用范围

使用 [`phymeo.detect`](p65-collision-m1.md) 查询同一模型中的形状对。表内编号对应几何构型及[公共查询示例](../../tests/collision/test_public_collision_catalog.py)。它们覆盖几何和扫掠查询。接触力、冲量和积分需要另行选择[动力学响应](p65-generic-collision-20261107.md)。

| 案例族 | 构型数 | 几何查询范围 |
| --- | ---: | --- |
| RR01 球–平面、球–球 | 5 | 固定法向半空间及平移球的首触、分离、显式过滤。[用法](p65-collision-m2-round.md) |
| RR02 胶囊–胶囊 | 6 | 有限轴、端帽、相切、重合轴和并列最近点。[用法](p65-collision-m2-round.md) |
| RR03 凸体–凸体 | 5 | 锐边满维凸体在静止或平移下的面、边、线段接触区间。[用法](p65-collision-m2-convex-hulls.md) |
| RR04 旋转胶囊–球 | 3 | 有符号定轴转动、途中首触与整段分离，另有端帽擦边及球独立平移。 |
| RR05 凸体–凹闭合网格 | 5 | 连通有向闭合网格的凹槽、穿壁及实体包含，保留双方材料身份。 |
| RD01 球–布面 | 5 | 平移球与三顶点独立仿射运动的双侧零厚面，含布顶点全在球外的情形。[用法](p65-collision-m2-sphere-face.md) |
| RD02 胶囊–布面 | 5 | 平移胶囊、完整有限轴与端帽，对双侧非退化零厚面给出最近区间和扫掠首触。[用法](p65-collision-m2-capsule-face.md) |
| RD03 有限圆边板–布 | 5 | 正面、背面、侧边、圆角、绕行与整面覆盖，有点、线段及面积见证。 |
| RD04 球–软体外表面 | 5 | 有向四面体外面及其归属。内部共享面陷阱按外表面合同返回 `surface_clear` 并且净距为正。[用法](p65-collision-m2-tetrahedral-surfaces.md) |
| RD05 变形布面–凸刚体 | 5 | 可变形三角面进入刚箱或一般凸体的首触、材料截面、真实边界与支撑方向。 |
| DD01 异体布面 | 5 | 双侧零厚仿射三角面与点–面首触，异体可复用局部顶点号。[用法](p65-collision-m2-triangle-pairs.md) |
| DD02 布边–布边 | 4 | 边内部相触、换序、分离与首触时间。[用法](p65-collision-m2-triangle-pairs.md) |
| DD03 同体布面 | 5 | 合法共享边和异处自接触由材料地址区分。[用法](p65-collision-m2-cloth-adjacency.md) |
| DD04 布–软体外表面 | 5 | 零厚布及受支持的恒定派生法向厚布与四面体外边界相交。[用法](p65-collision-m2-tetrahedral-surfaces.md) |
| DD05 软体–软体 | 6 | 四面体实体包含、交叠和外边界首触，塌陷时返回无效几何。[用法](p65-collision-m2-closed-volumes.md) |

## 如何查询能力

```python
from phymeo.geometry.collision_capabilities import get_collision_capability

capability = get_collision_capability("sphere", "capsule", "static")
print(capability.status, capability.route, capability.domain)
```

`owner_mode` 和 `backend` 默认分别为 `geometry` 和 `host`。指定其他执行者或后端时要重新检查状态，未登记组合会返回 `missing`。表中有静态见证不代表任意转动轨迹可求首触。曲面及软材料见[支持映射](p65-convex-support-pairs.md)。
