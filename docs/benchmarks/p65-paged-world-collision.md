# 分页多世界碰撞查询

`PagedWorldCollisionWorkspace` 可以在一次 detect 调用中查询总形状数超过 256 的世界集合。每个世界完整放在同一页，按注册顺序依次装入。每页调用一次原 WorldCollisionWorkspace，CUDA 页内沿用真实 TYX 批归约与分类。全部页返回后，调用方才看到本次接受的世界结果。[实现](../../src/phymeo/geometry/paged_collision.py) · [事务与材料核验](../../tests/scale/test_paged_collision.py)

## 页、预算与返回值

CollisionPageLimits 默认将每页限制在 256 个形状、8,192 个运动顶点和 32,640 个世界内诊断对。完整结果的配对行预算独立，默认也是 32,640 行。只要输入前缀已经越过总行预算就停止读取，报告该前缀实际需要的行数。单个世界超过页限时，CollisionPageCapacityError 提供世界、资源、所需值及预算，在分配配对表之前拒绝。默认最多驻留两个工作区，设为一个即可流式调度。布局还可受基础宽相字节预算约束，超过总驻留预算时先关闭最久未使用的页。

有配对的页按六个真实 CUDA 数组计其基础宽相内存，包括形状偏移、标签、逐顶点包络、形状界、三列配对索引和分类标记。每个成功页提交后读取数组的实际 nbytes，并记录当前值和观测峰值。窄相按形状申请的临时存储、CUDA 上下文和保留的公开世界诊断不计入这六个数组。空页以及只有单形状无配对的页可在 HOST 生成所需边界，设备提交为零。

```python
from phymeo.geometry.paged_collision import CollisionPageLimits, PagedWorldCollisionWorkspace

limits = CollisionPageLimits(resident_pages=1, resident_broad_bytes=200_000)
with PagedWorldCollisionWorkspace(world_models, "cuda", limits=limits) as batch:
    results = batch.detect(motion_by_world, policy_by_world)
    pages = batch.layout
    counters = batch.stats()
```
