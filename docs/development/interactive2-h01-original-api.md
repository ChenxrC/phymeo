# 原 HTML 示例兼容边界

名称兼容：根 `phymeo.Plane` 保留既有 `phymeo.geometry.plane.Plane` 含义，不覆盖为新的刚体形状。程序化刚体平面请使用 `phymeo.sim.Plane`。根 `Sphere` 没有既有同名导出，本轮 `phymeo.Sphere` 与 `phymeo.sim.Sphere` 是同一类。原 body 示例只使用 Box，不涉及这个名称冲突。

本项以 `Phymeo施工方案和接口设计.html` 实际显示的 JavaScript `targetExample`（第 372 行）为准。原 HTML 的 SHA-256 为 `70ca4ea5917dc8abd1e5f7f1b0f7ae1818258b9a26839bd0fdc121e492f49e33`。三段原代码、提取位置和摘要保存在 [H01 原文目录](../../tests/sim_v1/h01/source.json)。脚本只做 HTML 实体解码、UTF-8/LF 保存和补一个文件末尾换行，没有改写原调用。

## HOST 原文

第一段保留 `import phymeo as ph`、`ph.ModelBuilder`、`ph.SolverOptions`、`ph.solvers.SolverArticulation`、第四位置参数 `contacts=None`，以及 `a.read(fields=["joint_q", "joint_qd"], worlds=[17])`。根导出是现有 `phymeo.sim` 类型的同一对象；原 `phymeo.solvers` 仍是原包，其数值求解子模块继续存在。旧 `from phymeo import sim`、`step(..., contacts=None, dt=...)` 和 `State.snapshot()` 调用保持可用。

针对性验收为 `tests/sim_v1/test_html_target_api.py`。编写时未在本线程执行项目，安装后结果由统一验证记录补充。

在安装了新 wheel 的 Python 中，可从源码目录外运行下面的独立验收器。验收器不修改 `sys.path`，只在临时工作目录准备原例指定的相对 URDF 路径；安装包内的 URDF 必须与原参考文件摘要一致。

```console
python -I <checkout>/tests/sim_v1/h01/run_original.py --adapter host_robot
python -I <checkout>/tests/sim_v1/h01/run_original.py --adapter host_batch
```

第一条执行未改写的 HOST 原文。第二条只按原文紧随其后的说明将 `host_robot` 切换成 `host_batch`，输出明确标注这个变体。两条都保留原文的 1000 步、1 ms、零初态、原 PD 增益与前馈输入。原文文件不得经格式化器改写；H01 目录的 Ruff 配置将其排除，摘要测试会发现内容变化。

## State.read 的已实现范围

`fields` 可选择 `joint_q`、`joint_qd`、`drive_effort`、`contact_effort`。未选择字段为 `None`；不存在的字段或尚无载荷的初态请求力字段返回 `E_FIELD_UNAVAILABLE`。没有把不支持的 `body_q`、`particle_q` 等字段伪造为零。

`worlds` 使用外部世界键，拒绝布尔值、重复键和未知键。返回顺序遵循 Model 的世界槽顺序。Q、V 分开打包，广义驱动/接触力使用 V 范围。空字段或空世界选择允许只读元信息或空结果。结果保留选中世界的时间与已有 CommitStamp；初态没有运行实例戳。

`read()` 的数组由独立不可写字节支持，修改 ndarray 的形状或 dtype 头不会影响 State 后续读取。`snapshot()` 继续返回原来的可写副本。读取的是该缓冲区保存的已确认帧，不宣称它一定是求解器的最新帧；需要最新帧时使用 `solver.observe()`。未实现设计稿中的通用过期视图异常、字段单位表或设备借用视图，也没有赋予读取副本续算权限。

## 仍未原样通过的两段

| 原文 | 当前支持与缺口 |
| --- | --- |
| `builder.finalize(device=device)` 后直接 `ph.solvers.SolverMuJoCo(model)` | `finalize` 仍只冻结 CPU FP64 模型；同模型 MuJoCo-TYX 入口需要显式 `mode="interpret"` 或 `"cuda"`，使用 FP32 无接触子集。没有通过根别名暗选设备，也没有把原文提到的内部接触算作通过。原生接触另有独立入口和物理合同。 |
| `add_body(name=..., pose=ph.Pose(...), mass_properties=ph.ShapeMass(target_mass=1))`，再 `add_shape(..., ph.Box(half_extents=...), density=...)` | 现有接口接受完整 `RigidBody` 与已有 shapes；`Box.size` 是完整边长，`ShapeMass` 是整体密度。缺少 Pose、分阶段 body/shape 登记、逐 shape 密度和 target_mass 统一缩放。引入这些需要明确延迟质量冻结与句柄交易规则，不能仅通过重命名实现。静态/运动学 motion 也不能映射成同一个 fixed 标志。 |

第二段 MuJoCo 原文依赖前一段创建的 `ph`、`builder`、`arm` 及调用方给定的 `device`；它作为准确片段保存，不冒充独立可执行脚本。body/shape 原文来自 `reviewSections[2]`（第 344 行）的设计草案，也单独保存。

原文 0.2 m、1 kg 均质箱子的物理例子可以用现有接口表达。下例是明确标注的等价写法，不是原样通过：

```python
import phymeo as ph

builder = ph.ModelBuilder()
shape = ph.Shape("box_collision", ph.Box((0.2, 0.2, 0.2)))
box = builder.add_body(
    ph.RigidBody((shape,), ph.ShapeMass(125.0)),
    name="box", base_position=(0.0, 0.0, 1.0),
)
model = builder.finalize(device="cpu")
```

该例质量为 1 kg，质心在形状中心，三个主惯量均为 `1/150 kg·m²`。质量在现有完整刚体声明验证中确定，不宣称实现了设计稿的“最终一次 finalize 才计算”时序。
