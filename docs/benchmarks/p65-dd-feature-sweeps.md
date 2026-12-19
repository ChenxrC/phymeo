# 运动柔性三角面的正余量首次进入

`sweep_deformable_features` 接受注册三角材料面的仿射节点轨迹与两项米制阈值。每条返回路径处理一个实际顶点–面或规范无向边–边，分别给出 `search` 与 `contact`。归一化时间 0 和 1 对应输入两端姿态。正常完成时，省略的特征全程没有达到搜索阈值。[公共运动查询](../../src/phymeo/geometry/deformable_feature_sweep.py)

```python
with ph.CollisionWorkspace(model, "cuda") as work:
    sweep = ph.sweep_deformable_features(
        model, affine_node_paths, work,
        search_distance_m=3/32, contact_distance_m=1/16,
    )
    if sweep.status == "ok":
        earliest_compression = sweep.first_force_entry_interval
```

每个阈值的 `first_touch` 是首次满足 d ≤ R 的时刻，`first_entry` 给出 d < R 的下确界并附带一个已经严格在内的采样。初始就在层内时两者均从 0 开始。若起点只等于阈值，开离可没有严格进入，闭向则下确界为 0、内点采样晚于 0。纯切触只有闭事件。每个事件的 `sample_time`、`sample_relation` 与两侧世界点、材料权重对应同一实际采样。若代数根不能由时间浮点数精确表示，`distance_error_bound_m` 用双方最大节点速率和时间括区限制采样距离与事件距离的差。

### 判据与资源边界

对原始二进制节点坐标，用有理数构成各子特征的距离与有效性多项式。顶点–面包括三个端点、三条有限边及合法的面内投影。边–边包括四种端点组合、四种端点–有限边与两条边内的非平行最近对。平行时由端点–边覆盖整个最小距离。在实际见证处保留完整最近点区间。Sturm 链隔离可能改变符号的根，公共根用最大公因式核对。在各无根开区间内，候选投影和距离不等式的真值恒定。独立的实际内点采样用于定位材料见证。[精确符号判据](../../src/phymeo/geometry/_deformable_feature_roots.py)

同一材质拓扑、同世界/排除和无向边归并沿用离散特征接口。设备包围盒覆盖每个仿射材料顶点的完整端点范围。HOST 在有限原语上验证时间与材料点。默认归一化时间目标宽度为 2⁻³⁶，根工作预算为 131,072。时间分离精度、根工作预算、候选预算或完整输出容量不足均有显式状态，失败批不发布部分事件。任一面在中途或端点退化时，整批返回未决。[静态特征定义](p65-dd-material-features.md)
