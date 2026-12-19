# 由柔性材料特征施加实际节点力

`DeformableFeatureLoadSystem` 对离散 VT 和无向 EE 分别施加一个无摩擦法向层。输入采用已有的 `CollisionModel`、`ParticleAttachment` 与 `NormalLayer`。两个材料点的速度以各自的原节点权重插值，沿第一侧到第二侧的分离法向求相对速度，按同样的权重把等反力分配到双方节点。[法向力层](../../src/phymeo/solvers/deformable_feature_loads.py) · [材料特征](p65-dd-material-features.md)

```python
loads = ph.DeformableFeatureLoadSystem(
    collision_model, material_bindings, ph.NormalLayer(1/16, 128.0),
    search_distance_m=3/32,
)
with ph.CollisionWorkspace(collision_model, "host") as work:
    frame = loads.sample_particles(state, work)
    result = ph.SemiImplicitSolver().step(
        particle_model, state, frame.step_inputs(external_forces), dt,
    )
    if result.report.accepted:
        next_frame = loads.sample_particles(result.state, work)
```

也可给 `sample_particles` 传入已求好的 `features=`。复用要求同一碰撞模型、完全相同的全部材料面位置、两距离阈值和拓扑环数。改变速度仍会在本次采样中重新求站点速度。已有观测失效、搜索或输出容量不足、活跃特征没有分离法向及力核返回无效数值时，先前成功的 `last_sample` 保留。节点力只读，`step_inputs` 返回独立的力数组。
