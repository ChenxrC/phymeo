# 用 ModelBuilder 构建场景

在仓库根目录运行 `python examples/newton_style/build_arm_scene.py`。示例读取同一份固定基座 URDF，在世界 17 的左右两侧各放一台机械臂。左臂的转轴和滑轨都受驱动，右臂只驱动滑轨。

```python
from phymeo import sim

b = sim.ModelBuilder(world_key=17)
arm = b.add_urdf("tests/reference_newton/robot/arm.urdf",
                 name="right", base_position=(0.5, 0, 0),
                 actuated_joints=["slide"])
b.set_initial_state(arm, q=[0.25, 0.05], qd=[0, 0])
b.set_drive(arm, kp=12, kd=1, effort_limit=8)
model = b.finalize(device="cpu")
state, control = model.state(), model.control()
control.set_joint_targets(arm, q=[0.1])
assert model.find_instance("right", world=17) is arm
assert model.lookup(arm, "joint", "slide").local_index == 1
```

### 登记、坐标与驱动

- `base_position` 使用米，`base_orientation` 采用 xyzw。两者表示源资产到世界的刚体变换。实例可共享解析记录，各自保有初态、基座位姿、驱动和控制切片。
- `q` 与 `qd` 覆盖所有活动关节，分别使用 Q 和 V 顺序。`actuated_joints` 的顺序决定 D 通道顺序，省略时使用全部活动关节，空序列声明被动实例。`set_drive` 可接收标量或 D 维向量，检查非负增益和额定力限。初态也检查被动关节的位置和速度范围。
- 默认速度和增益为零。标量关节的默认位置取合法区间内最接近零的位置。有额定力限的关节默认使用该上限，缺少额定值的通道初始限力为零。`add_asset` 可放置已解析的 `AssetRecord`，对 Q/V 维数不同的布局要求显式给出 `initial_q`。
- `lookup` 将实例句柄和原始名称一起解析，例如 `("joint", "yaw")`、`("link", "tool")`、`("collider", "tool/marker")`、`("visual", "tool/display")`。链接名称的局部序号用于查询拓扑。驱动力的索引使用驱动通道布局。

### 何时重新读取或冻结

每次 `add_urdf` 都核对源 XML 和实际碰撞 OBJ 的内容。同一路径、依赖字节、重力、解析选项都相同时复用解析记录。解析器直接消费这些已取样的字节。两个不同的源路径分别保留其来源。显示几何在此只登记名称，外观网格和纹理留给渲染资产管线。

`finalize()` 冻结已登记的输入。再次编辑初态或驱动后重新调用它，会生成具有独立身份的新模型。磁盘文件变更通过下一次导入生效。`physical_fingerprint` 标识冻结内容，`build_key` 还绑定设备和精度。当前构建档为单世界 CPU/FP64。浮动基座 URDF、其他设备和求解器预编译均返回明确的能力错误。
