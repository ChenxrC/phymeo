# 单页世界的紧凑形状对接触缓冲

可选的 `CompactWorldContactWorkspace` 给求解器返回每世界的阳性接触、诊断与所需容量，记录沿用原 CollisionPair。一个形状对可以携带多个材料点、曲面支撑或首次时间区间。运动接触的终点见证和首次接触见证分别保存在原字段。统计单位是形状对。每个四面体对的 solid 轨迹随阳性记录保留，整身四面体占据汇总和完整包围盒在原诊断入口中。[实现](../../src/phymeo/geometry/compact_contacts.py) · [专项测试](../../tests/scale/test_compact_world_contacts.py)

```python
from phymeo.geometry.compact_contacts import CompactWorldContactWorkspace, ContactBufferLimits

with CompactWorldContactWorkspace(world_models, "cuda") as workspace:
    by_world = workspace.detect(
        motion_by_world, policy_by_world,
        limits_by_world={37: ContactBufferLimits(contacts=512, diagnostics=32)},
    )
    result = by_world[37]
```

## 接触、诊断与发布

hit、touching、overlap 进入 contacts，保留原顺序、两侧形状键、法向、材料地址及全部原迹线。候选中的正间隙分离和仅共享材料点的相邻形状不进入阳性接触。invalid_geometry、unsupported、unresolved 与未来未知状态进入 diagnostics。已确认重叠但明确缺少可用支撑深度或唯一法向时，阳性记录和对应诊断可以同时出现。

原 CollisionPolicy 的候选预算先执行。候选超限时有实际 required_candidates，两个尚未求出的输出需求为 None。窄相完成后再分别校核接触和诊断容量，任一超过时返回两项真实需求和具体 overflow 类型，两个输出缓冲均为空。该世界的上次接受记录保留，邻居仍能推进查询。整体设备故障当次全部撤回，重试会重建设备工作区。

CUDA 继续执行原包络归约和宽相分类。HOST 读取完整边界和分类标记，在建立形状对对象前选择原全局槽，再运行既有窄相。掩码、排除和普通球等已证明分离的槽可直接略过。闭网格、凸包、板、四面体及新形状的分离标记仍送原验证，以保留可发生在 AABB 分离处的几何错误。没有改变设备配对表的大小。
