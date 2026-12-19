# 通用碰撞检测入口

同一个模型可以同时登记刚体、布面和四面体，用 `phymeo.detect(model, motion, policy, workspace)` 查询全部形状对。一次调用返回每一对的稳定身份、筛选原因和几何结果。求解器可以独立消费这份结果。[公开模型](../../src/phymeo/constraints/collision_shapes.py) · [配对和见证](../../src/phymeo/geometry/collision_pipeline.py)

## 最小使用示例

```python
import phymeo as ph

ball = ph.CollisionKey(world=0, body=1, shape=0)
cloth = ph.CollisionKey(world=0, body=2, shape=0)
model = ph.CollisionModel((
    ph.CollisionShape(ball, "sphere", (7,), radius=0.25),
    ph.CollisionShape(cloth, "triangle", (12, 18, 31)),
))
motion = {
    ball: ph.CollisionMotion([[0.0, 0.0, 0.20]]),
    cloth: ph.CollisionMotion([[-2, -1, 0], [2, -1, 0], [0, 2, 0]]),
}
with ph.CollisionWorkspace(model, backend="host") as workspace:
    result = ph.detect(model, motion, ph.CollisionPolicy(), workspace)
    pair, = result.pairs
    assert pair.family == "RD" and pair.status == "overlap"
    gap = pair.witness.gap_m  # 约 -0.05 m
```

模型按世界、物体、形状 ID 排序。材料顶点 ID 与形状的几何版本独立保留。柔体顶点可以各自作仿射运动。同一世界和柔体内，重复出现的材料顶点 ID 必须提交相同起点和终点。查询会在上传前拒绝冲突。刚体可提供平移端点，或用 `RigidTurn` 指定移动转心、世界轴和有符号转角。转动时用原顶点到转心的 L1 距离包住整段圆弧，允许候选偏多。同体刚体形状互相过滤。同体柔性面即使共享顶点仍保留候选，后续窄相负责判断合法邻接。

可用 `backend="interpret"` 或 `backend="cuda"` 选择对应的 TYX 后端。设备执行宽相，部分窄相和见证复核由 HOST 完成。检查 `candidate` 和 `status` 再读见证。遇到 `unsupported` 或 `unresolved` 时无法确定几何结果，不能当作分离。容量不足时检查所需条数，扩大容量后重试。见[形状配对与适用范围](p65-collision-public-catalog.md)。
