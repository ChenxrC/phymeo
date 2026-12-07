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

## body → add_shape 的冻结时序

body/shape 原文来自 `reviewSections[2]`（第 344 行），作为准确片段保存在 `original_body_shape.py`。现在支持先 `add_body(name=..., pose=Pose(...), mass_properties=ShapeMass(target_mass=1))` 获得稳定句柄，再 `add_shape(..., Box(half_extents=...), density=...)` 登记形状。其外层上下文是 `ph`、`builder=ph.ModelBuilder()`、`device="cpu"`。

分阶段登记在 `finalize` 时计算质量、质心和质心惯量。每个 shape 的密度优先于 `ShapeMass(density)` 的整体后备密度；`mass=False` 的形状不贡献质量，视觉、碰撞、质量角色分别声明。`target_mass` 保持各形状相对密度和质心位置，统一缩放总质量与惯量。缺少质量来源等冻结失败不锁死 builder，可用 `set_mass_properties`、`set_shape` 或 `set_shape_density` 修正后重试；已返回的 Model 保持独立冻结。

`motion="dynamic"` 具有 Q=7/V=6 的自由刚体初态，`motion="static"` 是 Q=V=0 的固定物体。运动学 motion 尚无对应物理合同，明确拒绝。CUDA 机器人目标不接受该自由刚体例子。完整 `RigidBody(shapes, ShapeMass(density))` 旧接口保持在完整声明创建时验证和计算质量；没有把两种时序混为一谈。`Box(size)` 仍取完整边长，新增 `half_extents` 为半边长，不能同时传两者。

原文 0.2 m、1 kg 箱子的质心在形状中心，三个主惯量均为 `1/150 kg·m²`。精确原片段与质量角色、缩放、修复、旧模型隔离的专项测试为 `tests/sim_v1/test_builder_body_staging.py`。原片段的源码外执行入口：

```console
python -I <checkout>/tests/sim_v1/h01/run_original.py --example body
```

下面的旧完整声明写法仍等价可用；它不是分阶段接口的替身：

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

## CUDA 原文的明确范围

第二段 MuJoCo 原文依赖前一段创建的 `ph`、`builder`、`arm` 及调用方给定的 `device`。运行器使用未改写的第一段建模前缀提供上下文，再设 `device="cuda"`，执行准确保存的第二段 1000 步、1 ms 原文；不会执行前一段 HOST 求解器，也不会改写原例去插入模式参数。

`finalize(device="cuda")` 冻结可识别 CUDA 目标，不创建 CUDA 上下文或编译器。它与同一 builder 的 CPU 模型共享 `physical_fingerprint`，而 `build_key` 包含设备目标。模型初态与公开 State 是 CPU FP64 数据；真正 MuJoCo-TYX 动力学为 FP32，不能称为设备 FP64。`SolverMuJoCo(cuda_model)` 选择真实 `mujoco-tyx-cuda`，无解释模式回退；显式选择其他 mode 会失败。CPU 模型仍保留此前的显式 `mode="interpret"`/`"cuda"`、`contact_mode="none"` 接口。HOST、旧 DeviceTyx 与图入口不会消费 CUDA 目标冒充对应设备绑定。

该目标限定单世界、单个普通固定基座 RobotAsset、1–8 个标量 R/P 关节、有限位置域以及精确 normal FP32 或零初态；支持驱动重排和子集。默认 `internal` 保留零或一个物理 sphere，证明整个声明没有潜在物理配对。原 arm 的 `tool/marker` 球保留原链接、位置、半径、碰撞掩码和已验证的运动链接质量/惯量映射；视觉 `display` 盒子不是碰撞体。两个 collider 即使当前相距很远、属于同一 body 或有过滤规则也保守拒绝。没有删掉几何再把无接触运行称为 internal，也不据此声称一般活动 internal contact 或 external contacts 已通过。

编译后按名字校验关节、链接、Q/V 地址、驱动、质量/COM/惯量及球体；运行时校验实际 backend、零潜在配对和每一步 receipt。控制沿用已有有界 PD 加前馈，一次 TYX prepare/validate/commit；原生限位未冒充 HOST 限位，而是提交前检验物理关节域。1 ms 正常舍入到 FP32，公开时间累计请求 dt，诊断同时保留有效 h、原生时间及差值。dt 不等于源步长、溢出/下溢和不支持精度均拒绝。

```console
python -m pytest tests/sim_v1/test_cuda_model_target.py tests/sim_v1/test_mujoco_model.py --tyx-mode=cuda --require-tyx
python -I <checkout>/tests/sim_v1/h01/run_original.py --example device
```

后一命令必须在具备真实 CUDA 与已安装 MuJoCo/TYX 的 wheel 环境运行。输出包含准确脚本/资产摘要、导入位置、实际 backend、几何位置/半径/owner/质量、物理和存储精度、步数、时钟和最终 q/qd。关闭后的 `solver.diagnostics` 是独立只读意义的报告副本；修改返回容器不改变保存的报告。专项测试还覆盖非法设备、空模型、非精确初态、第二碰撞体、编译映射篡改、旧 CPU 模式、子集 D 和单次推进。代码编写本身不作为 CUDA 执行证据，实际统一验证结果由父线程记录。

## 安装包实测

产品提交 `f86bbbd86ea530a1bc8d7f56618a3d852ee7c63c` 从干净 Git 导出离线构建，wheel 为 4,054,696 B，SHA-256 为 `ac4123d4e8e1beb728f8ef7495965ae791d03a9f51b5892a21c83e342b07cc7f`。在独立安装环境用 `python -I` 从源码外运行。四次导入的包均位于新环境的 site-packages，标准错误输出均为空。

| 原示例及入口 | 结果 |
| --- | --- |
| 单臂 host_robot、host_batch | 各完成 1000 步，时间 1 s；两者最终两关节的位置和速度逐位一致 |
| 先登记刚体再挂接形状 | 冻结后质量 1 kg，保留质心、质心惯量、形状名称和初态 |
| 单臂 SolverMuJoCo + CUDA | 1000 次实际设备步进，两个关节的最终位置约为 0.01746541 和 0.02783446；单球绑定到 tool/marker，潜在接触对为零 |

[四份源码外运行结果](evidence/interactive2-20261208/README.md)
