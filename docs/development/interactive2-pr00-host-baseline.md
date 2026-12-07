# 场景构建迁移的 HOST 基线

2026-12-07，在 `codex/interactive2` 上完成 PR00 的 00-A 和 00-B。对照的引擎版本为 `codex/dev@a723dd7ddc0f944fedfd78e2c9ab31a4c11379ba`。PR01 起可以用相同输入比较新接口每一步发布的状态。

## 输入与调用方式

[输入清单](../../tests/sim_v1/pr00/inputs.json) 固定世界键 17、机器人键 1、关节顺序、初态、重力、PD 增益、限幅和控制序列。[原始 URDF](../../tests/reference_newton/robot/arm.urdf) 使用内嵌几何，外部资源数为零。固定基座的 yaw 使用 rad 和 N·m，slide 使用 m 和 N。两者初始位置、速度及目标位置均为零。两组都以 1 ms 推进，无外部接触对。

| 路径 | 构建 | 控制与发布 |
| --- | --- | --- |
| direct | `ContactSceneBuilder.add_urdf` 后 `build(backend="host")` | 按 body 键提交 `RobotCommand`，读 `state` 和 `observe()` |
| compiled | `load_urdf` → `ArticulationWorld` → `SceneDeclaration` → `compile_scene` | 按 world 键调用 `set_controls`，分别读取 `step` 返回的接受掩码和 `snapshot()` |

## 实测结果

每种控制与每条路径都从独立初态开始。在本机两条路径上，所有已发布帧的步号、时间、q、v、驱动和接触广义力均逐元素相同。编译 HOST 工厂复用了直接 HOST 动力学，因此此结果适于检验场景映射、控制与发布语义。GPU 及跨算法精度有独立的验收阶段。

| 用例 | 两条路径各自的结果 | 留存证据 |
| --- | --- | --- |
| V01 资源与输入 | URDF SHA-256 为 `a909b3ff3d5aeb9a217a81e993d91661ba303e557d533fc88f79769767980d76`，加载关节为 yaw、slide，力／力矩上限为 12 和 8 | [输入清单](../../tests/sim_v1/pr00/inputs.json) |
| V02 弱前馈 0.1 N·m、0.2 N | 1000 次尝试全部接受，末帧 yaw = 0.017465404765889078 rad，slide = 0.027834475119036316 m | [直接轨迹](../../tests/sim_v1/pr00/reference/weak-direct.json.gz) · [编译轨迹](../../tests/sim_v1/pr00/reference/weak-compiled.json.gz) |
| V03 强前馈 1 N·m、2 N | 第 593 次尝试被拒绝。最后确认时间为 0.5920000000000004 s，slide = 0.2497575826396753 m。拒步前后读回的帧相同 | [直接轨迹](../../tests/sim_v1/pr00/reference/limit-direct.json.gz) · [编译轨迹](../../tests/sim_v1/pr00/reference/limit-compiled.json.gz) |

直接路径报 `ValueError`，原因为关节位置将超出资产区间。编译路径报 `PhysicsStepFailure` 并保留原异常，`accepted_worlds={17: False}`、`acceptance_known=True`、`physics_accepted=False`、`needs_reset=False`。此项只覆盖有明确结果的单世界拒步。

## 复验

在仓库根目录运行下列命令。环境需有本项目依赖与 pytest。本轮使用 Windows、Python 3.11.15、NumPy 2.4.6、pytest 9.1.1，已核对导入位置为当前分支的 `src/phymeo`。三个测试均已通过。

```powershell
$env:PYTHONPATH = (Resolve-Path src).Path
python -m pytest -q tests/sim_v1/pr00/test_legacy_host.py
```

[回归测试](../../tests/sim_v1/pr00/test_legacy_host.py) 在同一次运行中严格比较两个旧入口，再逐字段对照已保存的完整精度轨迹。跨次 FP64 对照容差为 `atol=1e-10, rtol=1e-8`，步号、接受掩码和异常记录必须相等。轨迹中的 `frames[0]` 是初态，`accepted[i]` 对应第 i+1 次尝试，拒步不会增加帧。压缩的 JSON 保留全部已发布的采样值。

需要单独采集对照时可运行 `python tests/sim_v1/pr00/legacy_host.py artifacts/new-host-capture`。目标须为新目录，常规测试只读仓库基线。下一批 PR01 先定义模型与实例身份、句柄边界、状态复制和提交回执。
