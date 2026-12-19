# 不同动力学模型在同一物理子步发布

`phymeo.TyxBatchedScene` 为独立世界按实际求解器分组。自由球和受控滑轨共用常驻状态及一个推进核。三节点布与有限胶囊滑轨共用材料力核、几何验收和实际节点/滑轨积分。世界键在两组间唯一，原材料和驱动历史保留。下面的 `worlds` 可交错登记 `FreeSphere`、`PrismaticSlider` 和 `ClothLinkWorld`。[公共实现](../../src/phymeo/runtime/batched_scene.py) · [完整构造例](../../tests/scale/test_batched_scene.py)

```python
with ph.TyxBatchedScene(worlds, "cuda") as scene:
    scene.set_controls({slider_id: drive_packet})
    result = scene.step(1 / 256, {cloth_id: cloth_loads})
    if result.accepted[cloth_id]:
        normal_n = result.contact_results[cloth_id].audit.sample.normal_force_n
    state = scene.snapshot([slider_id, cloth_id])
```

材料组先计算待发布状态及力的原始记录。常驻组随后推进，并在同次设备状态读回后切换缓冲。两组都完成后才交付该步的组合结果。某一世界因自身容量不足被拒绝时，其材料状态与上一次的力审计仍然可读。设备异常则使整次调用的已发布状态保持在入步点。显式的局部复位或恢复只作用于指定的世界。
