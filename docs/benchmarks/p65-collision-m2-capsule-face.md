# 胶囊整轴与有限布面

`phymeo.detect` 可以查询静止或平移的刚胶囊与双侧、零厚三角形。三角形的三个材料点可以各自作仿射运动，整步须保持非退化。胶囊使用两个有序的轴端点和一个正半径。线段到有限三角形的最近点带有空间参数和三角形重心坐标。扫掠另外求步内首次接触的时间。[线段–三角形距离参照](https://raw.githubusercontent.com/davideberly/GeometricTools/master/GTE/Mathematics/DistSegment3Triangle3.h) · [带最小距离的连续检测参照](https://ipctk.xyz/cpp-api/ccd.html) · [Phymeo 实现](../../src/phymeo/geometry/_capsule_triangle_sweep.py)

```python
import phymeo as ph

face = ph.CollisionKey(0, 0, 4)
cap = ph.CollisionKey(0, 1, 8)
model = ph.CollisionModel((
    ph.CollisionShape(face, "triangle", (7, 13, 31)),
    ph.CollisionShape(cap, "capsule", (11, 29), radius=0.25),
))
paths = {
    face: ph.CollisionMotion([[0.5, -1, 0], [0.5, 1, 0], [0.5, 0, -0.25]]),
    cap: ph.CollisionMotion([[-1, 0, 0.75], [1, 0, 0.75]],
                            [[-1, 0, -0.75], [1, 0, -0.75]]),
}
with ph.CollisionWorkspace(model, "cuda") as work:
    pair, = ph.detect(model, paths, ph.CollisionPolicy(), work).pairs
    lo, hi = pair.sweep.first_t
    assert lo <= 1/3 <= hi
    first, last = pair.sweep.witness.capsule_axis_span
    assert first.axis_parameter == last.axis_parameter == 0.75
    assert first.face_point == (0.5, 0.0, 0.0)
```

## 结果与条件

- `pair.sweep.first_t` 给出归一化步内时间区间，宽度至多 2⁻⁴⁰。`pair.witness` 记录末态，`pair.sweep.witness` 记录区间内实际采样姿态。静态查询只返回该姿态的见证。
- `witness.capsule_axis_span` 给出轴上所有最近位置的两个极端，按输入轴端方向排列。每端保留轴参数、轴上世界点、三角形上世界点及三角形材料权重。唯一最近点重复两端。线接触保留整个区间。代表见证使用区间中点，胶囊两节点的权重为 (1−s, s)。交换形状顺序仍按同一胶囊方向解释区间。反转胶囊轴后参数随之反转。[公开见证类型](../../src/phymeo/geometry/collision_witness.py)
- 有符号间隙是最近轴–面距离减去胶囊半径，以原始坐标上的平方距离判定正负。当轴穿过面内时，见证保留轴上位置及布面材料点。此时接触法线和胶囊边界上的唯一点为空。零轴长有球的几何，两端材料 ID 仍可追踪，代表权重各为 1/2。
- 对于旋转轴或正厚度布面，进入窄相的候选返回 `unsupported`。布面在步内退化，候选返回 `unresolved`。`detect` 输出几何检测结果。力与运动响应由动力学模块承担。
