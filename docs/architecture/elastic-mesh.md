# 公共柔性体模型与 TYX 求解器（实验）

[四面体拉伸与卸载示例](../../examples/elastic_mesh.py)只调用一次 `finalize`。两个求解器分别从模型取得初态，使用同一顶点编号和相同的步进循环。

```powershell
python examples/elastic_mesh.py --device cpu
python examples/elastic_mesh.py --device cuda:0
```

示例把底面三个点固定，对顶点施加 1 N 向上的力，步长为 3 ms。第 10 步后卸载，第 20 步观察回弹。每次仅在 `StepStatus.ACCEPTED` 时交换 `a` 和 `out`。拒步时两份缓冲区均保留，可调整时间步或载荷从原状态重试。

[两档网格、独立 FP64 与 Newton 1.9.0 对照](../reports/elastic-mesh-2026-12-15.md)

[CUDA 大规模网格对照与复测方法](../reports/elastic-scale-2026-12-15.md)

## 网格声明与读回

- `builder.add_soft_mesh(vertices, tetrahedra, ...)` 接受 N×3 顶点和 M×4 四面体。导入时统一顶点绕序，外表面剔除相邻单元共享的内部三角面。
- `builder.add_cloth_mesh(vertices, triangles, thickness=..., ...)` 接受 N×3 顶点和 M×3 三角形。厚度以 m 为单位。`bending_stiffness` 以 N·m 为单位，默认 0，仅计算膜内弹性。正值启用平坦静止构型下的内边弯曲近似，暂不支持预弯折角。
- 两者都要求密度 `density`（kg/m³）、杨氏模量 `young_modulus`（Pa）和泊松比 `poisson_ratio`（0 ≤ ν < 0.5）。单元质量均分给各顶点，`pinned` 使用本次网格的局部编号，固定点的逆质量为零。
- 两个入口都按输入顺序返回粒子句柄。用 `node.index` 访问 `control.force`、`state.position` 和 `state.velocity`。`model.particles.meshes` 中的 `elements` 和 `surface` 存放全局索引，`rest` 使用网格局部编号。复制世界后，索引随各自的顶点偏移更新。

## 求解范围

公共模型保存静止网格、质量、材料和表面拓扑。XPBD 和 VBD 共用粒子状态发布、批量重置、接触查询与应变计算，分别组织各自的迭代。VBD 的[顶点分组](../../src/phymeo/backends/_vertex_blocks.py)和[局部块求解内核](../../src/phymeo/backends/_vbd_kernels.py)在 PHYMEO 内实现。TYX 在 CPU LLVM 和 CUDA 上计算每个顶点的梯度、曲率修正和 LDLᵀ 求解，主机负责准备分组，TYX 计算弹性残差并归约。独立进程测试禁止导入 Newton 和 Warp 后运行拉伸与卸载示例，外部参考引擎仅用于可选对照。

两者默认共用 St. Venant–Kirchhoff 应变能，三角形采用平面应力。默认 XPBD 按单元着色投影应变约束，VBD 按顶点着色，对每个活动顶点求解局部 3×3 系统。两者停止条件不同。XPBD 检查包含柔度和乘子的约束残差，VBD 检查按质量缩放的隐式欧拉平衡残差（默认 1e-7 m）。相同迭代次数和容差不保证结果逐值相等。

纯四面体网格可在同一份公共模型上选择另一种材料。下例适用于已通过 `add_soft_mesh` 和 `finalize` 创建的模型。

```python
with sim.solvers.SolverXPBD(model, tet_material="neo_hookean") as solver:
    a, out, u = model.state(), model.state(), model.control()
    receipt = solver.step(a, out, u, dt=0.00025)
    if receipt.status == sim.StepStatus.ACCEPTED:
        a, out = out, a
    else:
        print(receipt.diagnostics["report"])
```

- `stvk` 保持原有默认行为。`neo_hookean` 使用稳定 Neo-Hookean 应变能，每个单元联合求解两项约束。两者的小应变参数来自同一个杨氏模量和泊松比，大变形响应有差别。
- `neo_hookean_split` 供对照 Newton 1.9.0 XPBD，要求泊松比大于零。它独立投影迹与体积约束，小剪切刚度与稳定版不同。两种新模式都要求场景中的弹性网格全部为四面体，暂不支持三角膜混用。
- 两种新模式可选 `fixed_iterations=True` 强制跑满指定轮数。默认按残差提前结束。两者都拒绝翻转或最终残差超限的候选，调用方可用原状态缩短步长重试。CUDA 可设置 `cuda_graph=True`，CPU 使用 TYX LLVM。

[材料公式、时间步适用范围与实测对照](../reports/elastic-neo-hookean-2026-12-15.md)

| 能力 | SolverXPBD | SolverVBD |
| --- | --- | --- |
| 四面体、三角膜、平坦静止构型弯曲 | 支持 | 支持 |
| 顶点与水平地面、分世界载荷、批量局部 reset | 支持 | 支持 |
| 独立距离约束、球粒子接触 | 支持 | 拒绝绑定 |
| 单网格自碰撞，顶点对面和边对边 | 实验支持 | 实验支持 |
| 一个同心刚性球与网格的双向法向响应 | 实验支持 | 实验支持 |
| 不同网格的双向接触和库仑摩擦 | 实验支持 | 实验支持 |
| 通过 SolverPhyCore 耦合多个刚体、关节连杆和旋转自由度 | 单世界 direct | 单世界 direct |

TYX CPU LLVM 和 CUDA 使用 FP32 投影与 FP64 弹性残差检查。单世界纯网格在设备上计算残差和地面穿透深度，direct 路径每轮回传至多 1 KiB 摘要。混合距离约束和粒子接触仍有主机检查。批量执行支持 direct。相同重力、每世界一个连续布局的等规模小网格可并行分色投影，各世界分别停止。每世界最多 1,024 顶点、512 个单元及弯曲项之和。含地面、接触、额外粒子或距离约束时仍按世界求解。可为 CUDA 网格求解器传入 `cuda_graph=True`，默认关闭。支持 TYX 条件图时，单世界网格的预测、投影、残差停止、速度重建和固定地面的速度响应只回放一次图。每步回传一份 24 字节的停止报告，接触记录和调用方要求的状态读回另计。合批网格也能整步回放，每步清空各世界的收敛标记，已收敛的世界独立停止。拒步时才追加查询失败世界。缺少条件节点的自适应求解仍逐轮回放。动态几何筛选和结果提交仍在图外。刚柔耦合可分别回放网格、接触与刚体计算。参见[实测范围与限制](../reports/elastic-pressure-2026-12-15.md)及[接触与间歇调用实测](../reports/elastic-complex-2026-12-15.md)。

批量接口在首次推进前依次调用 `batch.enable_device_publication()` 和 `scope = batch.prepare_mesh_graph()`，再用 `batch.enqueue_steps(1, execution_mode="cuda_graph")` 和 `batch.synchronize()`。求解器须显式指定 `cuda_graph=True`。准备动作不推进时间，重复调用返回同一范围。仅支持一个驻留世界或一组合批网格。`step` 表示每步回放一次，`iteration` 表示主机控制迭代，结果仍由批量接口验收和发布。

单世界纯四面体的 CUDA Neo-Hookean 固定预算为 2 至 128 轮时，每轮仍检查翻转和非有限值，最后一轮执行完整 FP64 残差验收。没有改变自适应停止、混合约束或多世界的逐轮判定。固定预算的纯四面体在 direct 下也可在同一条 CUDA 流上依次启动预测、投影、终态校验和速度重建，直到读停止报告才同步。此路径不捕获图。

单世界设备驻留整步图分别绑定两个缓冲区的读写方向。图把输入复制到工作区，把输出写入候选区。回传停止报告时已同步，只有接受才交换缓冲区。批量提交多个子步时，后续子步在工作区继续试算，提交时以最后一个子步的结果覆盖候选区。每次修改控制后，保证上传在下一次图回放前完成。

有固定地面时，设备端在每步检查冲量有限性，将接触标志、间隙和四个冲量分量保存为每顶点 24 字节。设备驻留整步图在两个状态区各增加一份接触缓冲区，10,000 个顶点共额外占用 480,000 字节。首次调用 `batch.read_contacts()` 才读取当前已接受帧的接触，重复查询复用同一份记录。下一轮试算、拒步和丢弃不会覆盖已接受的接触。单世界重置后记录为空。直接调用 Python `solver.step()` 依旧随回执返回接触。

### 细网格 VBD 的步长选择

在绑定批量执行前，可按静止构型估算每个外部时间区间的子步数。固定点不参与估算，取所有世界自由顶点中的最大局部频率。这个建议不会自动改动步长、轮数或容差。接触、大变形和坐标量级仍会影响收敛。

```python
with sim.solvers.SolverVBD(model, cuda_graph=True) as solver:  # CUDA model
    dt = 0.0005
    n = solver.recommended_substeps(dt)
    batch = solver.batch_execution(timestep=dt / n)
    batch.enable_device_publication()
    batch.enqueue_steps(n)
    batch.synchronize()
    state = batch.read_state()
```

一个区间对应 n 个实际物理步，tick 增加 n。控制输入在这 n 步保持不变，读回接触对应最后一个端点。失败时调用 `batch.discard_pending()` 保留已提交状态。参见[分辨率和收敛试验](../reports/elastic-scale-2026-12-15.md#细网格拒步)。

Python 直接使用上述建模入口。配套的 P2PE 开发版通过 C ABI 3 的 `PE_RegisterDeformableAsset` 和 `PE_SceneAddDeformableInstance` 提交网格，用 `PE_ReadStateFields` 读取主机顶点数据。独立网格选择 `xpbd` 或 `vbd`，刚柔双向耦合选择 `phycore` 并指定 `solver_options.elastic_coupling`。消费方须核对运行时能力，单凭 ABI 版本无法判断是否支持。

[回归测试](../../tests/sim_v1/test_elastic_mesh.py)覆盖独立求解四面体单轴平衡方程、刚体变换、载荷与回弹、弯曲、地面接触、拒步重试和局部重置。

## 第四阶段 · 多刚体和关节连杆

[机械臂与薄片示例](../../examples/elastic_arm.py)使用仓库的两关节 URDF。多刚体、旋转和机器人连杆都交给 SolverPhyCore。柔性域和多体域各自 finalize，保留各自的布局，用同一个回执确认两份状态。单个同心无摩擦球还可以使用下文的简化建模。

```python
a = elastic.state(), rigid.state()
out = elastic.state(), rigid.state()
control = elastic.control(), rigid.control()
with (sim.solvers.SolverXPBD(elastic) as soft,
      sim.solvers.SolverPhyCore(rigid) as mech,
      soft.couple_phycore(mech, clearance=0.0001, friction=0.25) as coupled):
    receipt = coupled.step(a, out, control, dt=0.001)
    if receipt.status == sim.StepStatus.ACCEPTED:
        a, out = out, a
        impacts = receipt.diagnostics["rigid_mesh_contacts"]
```

- 换用 SolverVBD 时步进循环相同。两个模型要求同一个世界、同一设备。CPU 使用 direct。CUDA 可选 direct 或下述整步、分段 Graph。在两个求解器首次使用前绑定。绑定后只通过耦合器推进和重置。
- SolverPhyCore 校验输入帧和步长，每步只解析一次控制。耦合器将同一组预测载荷用于接触试算，返回附加广义力。电机仍经原传动施加一次。没有接触时，预测只求解一个右端项，跳过接触逆质量计算。SolverPhyCore 确认刚体读回后，柔性求解器才写入自己的输出缓冲区。
- 默认使用编译后启用碰撞的球、盒、胶囊及已编译的凸网格形状。要排除地面等其他形状时，用 `shapes=["rig::ball", "rig::cap"]` 指定完整形状名。柔性域的地面单独通过 `add_ground_plane()` 声明。
- `clearance` 是正的表面留隙，单位 m，默认 0.1 mm。球和胶囊自动计入半径。盒体使用八角点、十二条棱和六个面，胶囊使用轴线和两个端点。凸网格复用自主编译器的凸包多边形，面内三角化的对角线不算作碰撞棱。法向指向刚体。切向冲量大小不超过法向冲量乘以 `friction`。该参数只作用于两域之间的接触。
- `rigid_mesh_contacts` 记录形状、来源连杆、世界坐标接触点、法向、柔性节点及权重、作用在刚体上的法向冲量标量与切向冲量向量，以及公共速度坐标顺序下的广义冲量。柔性节点承受等大反向的加权冲量。
- 柔性域先试算。刚体用接受帧的姿态、速度、驱动和外力、递归牛顿欧拉偏置力与质量矩阵预测。接触点雅可比为 J，节点权重为 w，接触逆质量矩阵为 `J M⁻¹ Jᵀ + Σ(wᵢ²/mᵢ) I`。多个接触点共享广义速度。先分配法向载荷再求解摩擦，避免盒角顺序受力产生虚假静摩擦。把 `Σ Jᵀ p / dt` 作为本步附加载荷传入 PhyCore，原始控制不被修改。
- 未收敛时返回 `REJECTED`，两份输出保持原值。刚体推进后读回失败时返回 `UNKNOWN`，不发布柔性候选。调用 `a = coupled.reset()` 并重新分配 `out`。控制由调用者持有。
- 当前为分步耦合。刚体轨迹采用一步线性预测，尚未同时迭代 PhyCore 内部的刚体碰撞、关节限位、被动项和柔性接触。高速旋转、持续堆叠、深穿透和大时间步下应单独验证。跨域路径尚未覆盖多世界批量和凹网格的逐三角形接触。

### 跨求解器验证

```powershell
python examples/elastic_arm.py --device cpu
python examples/elastic_arm.py --device cuda:0
python examples/elastic_arm.py --device cuda:0 --tyx
```

2026-12-15，XPBD 与 VBD 分别配合三个刚体后端运行。给 yaw 施加 2 N·m，薄片沿 +Y 以 2 m/s 撞击工具球，步长 1 ms。两种柔性求解器在同一刚体后端上的首步读数一致。薄片质量 0.45 kg，末速 0.94737047 m/s。示例独立按 URDF 惯量计算质量矩阵，验证关节动量变化等于驱动与接触的广义冲量之和。

| 后端 | 工具冲量 N·s | yaw rad/s | slide m/s |
| --- | ---: | ---: | ---: |
| mujoco_tyx CPU LLVM | 0.47368523 | 0.00739886 | 0.94320869 |
| mujoco_tyx CUDA | 0.47368523 | 0.00739902 | 0.94320863 |
| 原生 PhyCore CUDA | 0.47368523 | 0.00739895 | 0.94320869 |

[多刚体回归](../../tests/sim_v1/test_elastic_phycore.py)在一个世界同时使三张薄片撞击自由球、铰接胶囊和自由盒体。球绕 Y 轴约 −16.304 rad/s，铰链约 −12.026 rad/s，盒体四角合计约 0.36 N·s，竖直速度 1.2 m/s。验证总冲量、球的自旋、偏心力矩、库仑上限、连续五步、拒步重试、重置复现及读回失败后的恢复。

## 柔性体接触与同心单球简化路径

[球撞薄片和弹性块](../../examples/elastic_impact.py)与[接触回归](../../tests/sim_v1/test_mesh_contact.py)共用公共建模和步进契约。用以下命令在两个设备上运行。每个模型只 finalize 一次。

```powershell
python examples/elastic_impact.py --device cpu
python examples/elastic_impact.py --device cuda:0
```

### 建模与读回

- 在 `add_cloth_mesh` 或 `add_soft_mesh` 指定 `self_contact_distance`（m）。0 关闭自碰撞，正值表示该网格表面要保留的间距。它独立于厚度。只对同一份网格的非相邻表面进行顶点对面和边对边检测，剔除共享节点和一环邻接。不同网格之间取双方 `contact_distance` 的较大值，均为 0 时关闭。网格间摩擦系数取双方 `friction` 的几何平均，自碰撞使用自身的摩擦系数。默认无摩擦。
- 刚性球沿用 `add_body` 和 `add_shape(..., sim.Sphere(radius), ...)`。在含弹性网格的世界中，允许一个静止球或动态球。单个碰撞球的中心、质心和刚体原点必须重合，要求零初始角速度、零摩擦和零恢复系数。法向冲量通过质心，转矩为零，因此只为球心分配平移自由度。网格顶点保持原下标，球心追加在模型粒子数组末尾。按世界和名称调用 `model.particles.sphere_index("ball", world=0)`，用该行读取位置和速度或写入外力。该路径不创建第二份多体求解器状态。
- 通过 `receipt.diagnostics["mesh_contacts"]` 或 `batch.read_mesh_contacts()` 读取所属世界、接触类型、节点、权重、法向和法向冲量。第 i 个节点收到的冲量为 `weights[i] * (normal_impulse * normal + tangent_impulse)`，单位 N·s。球与三角面接触时第一行是球心，后三行是受力三角面的顶点。原有的地面接触仍从 `contacts` 或 `batch.read_contacts()` 读取。
- 同一世界的网格接触暂不和独立距离约束或球粒子碰撞组合使用。初始几何应分离，避免重合及将刚体直接放进已封闭的弹性块内。

### 数值边界

1. XPBD 或 VBD 先产生弹性候选。TYX CPU LLVM 或 CUDA 使用 FP32 执行扫掠包围盒、拓扑剔除、最近点与保守推进，按起点至候选位置之间的线性轨迹检测可能穿越。检测遇到重合且无法确定法向或迭代用尽时拒绝本步。
2. TYX 在 CPU LLVM 或 CUDA 上按颜色执行位置修正。更新候选后重新查询，随后对仍在接触的特征求解法向与切向速度冲量。位置修正与物理冲量分开，避免把消除穿透的修正直接计为弹射速度。
3. 接触采用分步求解，下一步的弹性计算使用修正后的网格。它没有同时迭代全部弹性项和接触项，也不保证任意大时间步、深穿透和持续多点摩擦下的可靠性。遇到拒步先保留输入，按原因修正初始几何或减小步长。每个世界先试算，整批接受后交换缓冲区。局部 reset 只清除所选世界的接触和控制。
4. 大组在设备端将连续 32 个面或边组成一块，以初末两帧的包围盒先剔除远离的块。保留原始特征编号及顺序，缓冲区不足时扩容并重算。最坏情况下候选枚举计算量仍为平方级。主机读回计数和候选结果，恢复稳定顺序、着色和检查残差。通用跨求解器路径在主机更新刚体运动学与质量矩阵，接触投影由 TYX 执行。P2PE Viewer 已验证布料、弹性块和球膜碰撞，未覆盖高密度自碰撞网格、CUDA Graph 或 Phyzoic 宿主。

### 验证记录

2026-12-15，CPU LLVM 与 CUDA 各运行 XPBD 和 VBD。时间步 1 ms，球质量 0.08 kg，半径 25 mm，初始高度 250 mm，初始竖直速度 −1 m/s。8 组均在第 25 步首次接触，连续推进 160 步后向上回弹。下表为 CPU LLVM 读数。四组场景分别与 CUDA 配对比较，球心最低高度最大差 0.000194 mm，末帧竖直速度最大差 0.00004471 m/s，累计竖直冲量最大差 0.00000543 N·s。这里比较三个汇总量，未逐帧比对全部顶点。

| 目标 | 求解器 | 球心最低高度 mm | 末帧竖直速度 m/s | 累计竖直冲量 N·s |
| --- | --- | ---: | ---: | ---: |
| 周边固定薄片 | XPBD | 197.90 | 0.0987 | 0.21345 |
| 周边固定薄片 | VBD | 197.89 | 0.0993 | 0.21349 |
| 底面固定弹性块 | XPBD | 218.22 | 0.0999 | 0.21353 |
| 底面固定弹性块 | VBD | 218.22 | 0.0995 | 0.21350 |

定向回归在 CPU LLVM 配置下通过 274 项，CUDA 配置下通过 149 项。两组包含重叠用例，按运行配置统计。另跑刚体专项 20 项和跨求解器专项 6 项，全部通过。CPU 组额外覆盖模型构建、标识、刚体质量、碰撞配对和关节测试。接触测试覆盖高速穿越、固定边界、批量局部重置、拒步保护、拓扑过滤和球半径。

独立动量算例中，0.15 kg 的球以 2 m/s 撞击质量 0.45 kg 的自由三角膜，接触点位于形心。完全非弹性法向碰撞的共同速度为 0.5 m/s，双方交换 0.225 N·s。另一个连通折叠薄片算例推进 8 步，关闭自碰撞时自由端穿过底层约 5 mm，设置 10 mm 间距后保持在底层上方 10 mm。

两张自由薄片斜向碰撞时，验证了两端总动量守恒和切向冲量达到 0.25 倍法向冲量。独立几何校验在 CPU 和 CUDA 上各比较了 120 组点面和 120 组边边的静态最近点、法向距离与 FP64 参考，绝对容差 2 μm，并验证缓存从 64 行扩容后无丢失、顺序稳定。

## 凸网格工具压缩软块

[压缩示例](../../examples/elastic_press.py)用一个移动关节驱动的 0.15 kg 凸网格工具以 0.5 m/s 的初速撞击底面固定的弹性块。连续 60 步，每步 1 ms。程序核对工具动量增量与接触广义冲量，输出最大单步平均法向载荷、顶部四个顶点中的最大下压量及工具末速度。

~~~powershell
python examples/elastic_press.py --device cpu
python examples/elastic_press.py --device cuda:0 --tyx
python examples/elastic_press.py --device cuda:0
~~~

最后一条需要配套原生 PhyCore 载荷。三个后端分别使用 XPBD 和 VBD，峰值载荷约 45.84 N，顶点最大压缩量分别约 2.443 mm、2.440 mm，末速度约为正向 0.097 m/s。该值对应当前离散模型，未做实物标定。

连续碰撞查询对旋转中的面进行保守推进。首次查询不能确认接触时，三角面内部投影可用几何法线重新计算。固定法线无法证明分离时，利用线性轨迹下点到面的有向体积三次多项式，只有整个区间满足间隙要求才判分离。仍无法确定时保留拒步。该处理仅覆盖本步内的线性插值。

### 双指夹持与摩擦

[双指夹持](../../examples/elastic_grip.py) 使用三个 MJCF 电机，夹爪已补偿自重，软块或薄片仅受重力和接触力，没有绑定或固定顶点。先夹紧 10 ms，再施加 6 N 提升力 50 ms。软块的每侧夹紧力为 3 N，薄片为 1 N。步长为 1 ms。每步核对驱动与广义接触冲量之和、三个自由度的动量增量和摩擦锥。

~~~powershell
python examples/elastic_grip.py --device cpu
python examples/elastic_grip.py --device cuda:0
python examples/elastic_grip.py --device cuda:0 --tyx
python examples/elastic_grip.py --device cuda:0 --frictionless
python examples/elastic_grip.py --device cuda:0 --graph --gap-ms 8 --target block
python examples/elastic_grip.py --device cpu --offset 0.006
~~~

居中夹持时，每个球形指尖可能同时压住同一条公共边两侧的面。近似平行的接触法线和共享顶点使逐行投影收敛缓慢。XPBD 与 VBD 共用 [TYX 刚柔接触内核](../../src/phymeo/backends/_rigid_contact_kernels.py)。CPU LLVM 和 CUDA 都以 FP64 顺序更新接触冲量，每一行使用本轮前面各行更新后的速度。最多 32 条接触时使用稠密接触矩阵，无摩擦时先尝试活动集法。更多接触直接累加刚体广义速度与柔性顶点的速度增量，避免构造完整接触矩阵。即使接触数量相同，每次求解仍刷新顶点映射与权重。

含摩擦的 2 至 8 条约束在逐行投影未收敛时，TYX 对整个接触组联合求解。平滑仅用于搜索候选。若联合求解停滞且预算有余，主机可用原有的秩揭示求解处理退化情况。两者共用最多 `min(iterations, 200)` 次线性化预算。CUDA 用一个线程块分列消元，并行计算线搜索候选，仍按原来的顺序选取步长。通用分段路径在主机准备几何、雅可比、逆惯量和目标速度。[TYX 接触组装与响应](../../src/phymeo/backends/_rigid_exchange.py) 计算接触矩阵、广义冲量和双向速度增量。主机把修正写入候选状态，检查未平滑的法向速度、互补条件及库仑摩擦锥。超过容差仍拒步。详见[刚柔接触实测与剩余开销](../reports/elastic-rigid-device-2026-12-15.md)。

偏移 6 mm 的薄片在对称轴上会产生极小修正。仅在耦合候选速度发生变化，且位移与按新速度计算的单步运动量均低于 FP32 最小正规数时，保留该轴原位置并将速度清零。输入和自由运动预测的下溢检查保持不变。

## 刚柔批量执行

已绑定模型的 XPBD 或 VBD 求解器可调用 `soft.couple_phycore_batch(rigid, up_axis="y")`。两域使用相同设备和单个世界，刚体沿用构造时设置的步长与执行模式。柔性网格在 Z-up 坐标中求解，接口负责转换刚体姿态和反力。

```python
with soft.couple_phycore_batch(rigid, up_axis="y") as pair:
    pair.step(2)
    vertices = pair.read_field("particle_position", by_world=True)
    contacts = pair.read_rigid_contacts()
    print(pair.progress)
    pair.reset()
```

批量接口管理柔性体状态和推进时钟。同步接口仍使用调用者的 out 及 StepReceipt。两者共享接触预测、几何查询和冲量求解。小规模无摩擦接触组用活动集联立求解共享顶点的约束，失败时回到逐行迭代，仍检查残差。反力只写入本步，随后恢复用户的外加载荷。某一步失败时，已经完成的子步不自动回滚，需 reset 才能继续读取或步进。

当前为分区耦合，预测器使用关节状态与外加广义力，不对所有驱动和接触做整体隐式迭代。通用分段路径每帧读入新的关节位置和速度。无肌腱模型可复用 TYX CPU LLVM 的运动学、质量矩阵和偏置力计算计划。肌腱模型保留逐项计算。

同步和批量两种入口都可以选择分段回放。给柔性求解器传入 `cuda_graph=True` 可回放网格和接触图，给刚体求解器传入 `execution_mode="cuda_graph"` 可回放刚体积分图。两项独立，默认都关闭。接触图按本帧的接触数、摩擦开关等选择工作区。即使重放同一张图，接触顶点、法向、速度和控制仍每步刷新。批量模式在回放刚体图前合成暂存的控制和接触反力，回放后恢复原外力。不能同时启用子步 PD。

### 单次回放的刚柔步

网格启用 `cuda_graph=True`，刚体启用 `execution_mode="cuda_graph"` 时，[整步计划](../../src/phymeo/backends/_coupled_graph.py) 为两个候选方向分别录图。每次推进只回放其中一张。支持单世界、Z 向上、转动与滑动关节树。可选择球、胶囊、盒或编译后的凸网格参与接触。要求关节索引与原生布局一致，最多 64 个自由度、4096 个候选特征对。浮动基座、球关节、肌腱、独立柔性地面、柔性体间接触、同步反馈驱动、子步 PD 和不兼容的控制绑定等仍使用通用路径。

1. 纯滑动树配球面时复用常量雅可比、逆质量矩阵和重力偏置。其他受支持的树使用[设备运动预测](../../src/phymeo/backends/_articulated_plan.py)，逐步更新运动学、质量矩阵与偏置，在设备端分解质量矩阵并预测顶点位置。
2. 图内按原顺序压紧接触。在实际接触点按祖先关节计算雅可比，保留旋转力臂，求解法向和切向冲量，将反力送入 PhyCore 积分。图内最多联立 8 个接触。容量不足、分解或约束检查未通过时丢弃候选，从原状态走通用路径复核。通用路径仍可拒步。
3. 每步在图外检查完成状态并统一提交。同步接口保留可编辑的输入、独立的输出和接触记录，未编辑的顶点不重复上传。批量入口按需读取顶点和接触。若用户已暂存命令，使用专门的图保留候选积分字段，重算前在设备端恢复。重置会销毁旧图，下一步按新缓冲区重建。

详见[间歇步进复测](../reports/elastic-rigid-device-2026-12-15.md)。以上开关属于 PHYMEO，本轮未修改 SDK。

分段路径在刚体积分前从本次候选缓冲区获取预测输入，以包含已暂存的外力。CPU 直接借用数组视图，施加接触冲量之前保存原外力。CUDA 按刚体缓冲区复用 TYX 打包计划，将关节位置、速度和外力合并到一次主机传输。整步路径跳过这次传输。可用 `tests/sim_v1/test_elastic_phycore.py` 检查两次交换缓冲区后的外力、提交前故障和 reset。


### CUDA 批量执行的已接受帧

对连续排列、等顶点数的 CUDA 弹性世界，在第一步前调用 `batch.enable_device_publication()`。
`batch.copy_particle_field_into("particle_position", destination, stream=stream)` 将已接受帧同步复制到调用方的连续 TYX `vec3f` 数组，速度字段为 `particle_velocity`。每个字段包含所有世界，按模型顶点顺序排列。输出流不能处于捕获中。同步 Python `solver.step(..., out, ...)` 不受影响。

- 独立网格无需网格表面接触时（含多工作区和融合多世界），预测从设备帧或上一个子步的工作区读取。检查有限性和残差只需回传摘要，接触诊断仍可能读回数据。主机 `read_state` 和 `read_field` 按需复制。
- 候选状态与已接受帧分开。待提交、拒步及丢弃都不覆盖可读帧。接受时复制到备用帧后交换。局部 reset 仅还原选中的世界并清除其控制力。
- 通用分段路径按接触节点和舍入修正行更新设备帧。整步路径可从已提交的设备缓冲区直接复制。渲染端仍可直接读取设备数据。单独的距离约束粒子集没有此输出能力。

### CUDA 四面体 XPBD

纯四面体且每个单元应变行数一致时，单世界 CUDA 工作区按颜色存放单元。泊松比为零时每个单元有 6 行，其余支持的泊松比有 7 行。合批多世界、混合单元和 CPU 仍用通用路径。仅字节完全相同的 FP64 系数表可共用，拉格朗日乘子始终逐单元独立。direct 在同一条 CUDA 流上顺序提交各颜色，在读取残差前同步。Graph 保持设备端停止规则。

大网格的 FP64 残差检查可先检查一部分单元。发现一项超差即可确定仍需下一轮，此时仍对所有单元检查翻转、位置和乘子有限性。只有全量检查通过才允许接受，达到迭代上限时也必须全量计算最大残差。此优化不影响弹性模型、约束顺序、时间步长和容差。见[四面体实测](../reports/elastic-scale-2026-12-15.md#四面体专项)。
