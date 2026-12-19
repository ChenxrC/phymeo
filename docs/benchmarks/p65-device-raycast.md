# 静态碰撞世界的 TYX 射线观测

`TyxRaycaster.query` 为每束射线在它指定的世界中返回最近表面的米制距离、原碰撞模型中的形状编号和世界法向。相机可以共享原点，扫描仪的每一束也可以拥有各自原点。每次显式传入当时的形状姿态。

```python
import numpy as np
import phymeo as ph
from phymeo.backends.tyx_raycast import TyxRaycaster

key = ph.CollisionKey(5, 7, 2)
rod = ph.CollisionShape(key, "capsule", (89, 7), radius=0.25)
model = ph.CollisionModel([rod])
poses = {key: ph.CollisionMotion([[-1, 0, 0], [1, 0, 0]])}
origins = [[0, 2, 0], [3, 0, 0], [1.4, 2, 0]]
directions = [[0, -4, 0], [-1, 0, 0], [0, -1, 0]]
with TyxRaycaster(mode="cuda") as rays:
    hit = rays.query(model, poses, origins, directions, world=5, far_m=4)
    np.testing.assert_equal(hit.distance_m, [1.75, 1.75, np.inf])
    assert tuple(hit.shape_index) == (0, 0, -1)
```

HOST 复用同一套已注册资产、世界筛选和当前姿态。无限平面和有限三角面各占一个面片，球占一个，非退化胶囊占两个外半球和中间的有限杆身。每个椭球、有限圆柱或有限圆锥各占一个解析形状条目。网格、凸包、四面体和规则高度场沿 HOST 的真实面拆分。设备上的每个工作项负责一束射线，测试所有面片和可见根，对闭合的 `[near_m, far_m]` 选最小距离，并一起写回原始形状索引和法向。距离相等时保留原稳定顺序。圆面的法向朝外，双侧平面的法向朝向来射线。未命中返回 `(+inf, -1, [0,0,0])`，索引对应的是全模型 `keys`，因此选中世界的局部编号可以重复。

计算为 FP32，以首束原点平移并应用二进制统一长度尺度，读回时恢复米。面片几何、归一化和几何输入校验在 HOST。有限特征尺寸小于本次计算尺度的四倍 FP32 机器精度会被明确拒绝，无法表示的输入、全批有歧义的运算和超过容量的查询返回错误。这里的深度和边界比较服从 FP32 的精度，特别贴近轮廓或两种表面深度接近时可能与 HOST 的 FP64 读数有差别。支持闭区间端点，若入口在近裁面之前则仍测试出口。默认容量最多 65,536 个面片、合计 67,108,864 次射线–面片测试，可通过 `max_ray_patch_tests` 减少每次上限。空世界或零束射线保留空观测且不发起内核。选中带圆角的有限板等尚未支持的形状会显式拒绝。此接口观测一个已给定的当前姿态。
