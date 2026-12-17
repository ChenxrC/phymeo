# PR02 用 ModelBuilder 构建场景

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

### 验收范围

| 用例 | 本批检查 |
| --- | --- |
| V06 | 无效登记保留名字和下一编号。同源双实例可按世界、实例和原名区分，单侧控制写入有独立切片。 |
| V07 | 固定基座欠驱动资产可实际导入并配置。浮动布局样本单独验证 Q=8、V=7。尺寸、被动关节限位、驱动额定值在修改时检查。 |
| V08 | 初始数组、放置、后续 Builder 编辑与已冻结模型隔离。源 XML、碰撞资源及加载选项参与导入身份，已冻结状态可重复分配。 |

实测示例输出为 `world 17, Q=4, V=4, D=3`。左臂目标为 `[0.0, 0.0]`，右臂初态为 `[0.25, 0.05]`、滑轨目标为 `[0.1]`。重复配置测试发现四元数二次归一化会改变指纹末位；现在每次编辑均使用登记时复制的源位姿，原样编辑保持完全相同的构建键。

Windows HOST 在新临时目录完成 316 项测试，耗时 16.38 秒。一项需要 TYX 的原生网格测试按本批范围排除。执行范围为 `tests/sim_v1`（排除已留存的 PR00 旧轨迹）、`tests/robotics/test_urdf_fixed_tools.py` 和 `tests/robotics/test_robot_mesh_assets.py`，标记过滤为 `-m "not tyx"`。首次运行使用系统默认 pytest 临时目录时遭遇权限错误；改用工作树内全新目录后，所有选中的测试均已执行。本批涉及的 11 个 Python 文件通过 Ruff 检查。

下一批 PR03 将冻结模型交给 HOST 单机器人求解器，并逐步对照已有直接调用的状态、时间、限位和提交结果。两台机械臂的示例在本批验收到场景装配与控制写入。
