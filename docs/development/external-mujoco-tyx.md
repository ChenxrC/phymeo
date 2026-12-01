# 外部 MuJoCo-TYX 后端

`from phymeo import MuJoCoTyxSolver, Stepper` 适用于从 `mujoco.MjModel`
构造的模型。求解器实现由单独安装的顶层包 `mujoco_tyx` 提供。Phymeo 负责准备状态、
绑定控制、验证候选状态和在 GPU 上提交事务。仓库内已有的
`phymeo.backends.mujoco_tyx` 保留自己的模型支持范围与入口。

## 环境

在单独的 Python 环境安装本仓库的 wheel 和团队提供的两个 wheel。
复现 2026-11-27 的 GPU 优化基线使用 MuJoCo `3.8.0` 和以下两个 wheel，以及配套的 CUDA 驱动和 NVRTC。

| 发行包构建 | SHA-256 |
|---|---|
| `mujoco_tyx-3.8.0.3+tyx.1-24cpustep` | `7f4d8aa4e3ebace4002479a500093b266d276a458f26921cbaeb1e7638376531` |
| `tyx_compute-0.2.0a1-25cpuwhile` | `98be6a2dd5e2bf252c6c9a5bf310ae1e6785e903667e751486377ad5b877f302` |

首轮 26 例整合回归使用了较早的 `23dispatch`。它和 `24cpustep` 的 Python 包版本号相同，
零约束容量（`njmax == 0`）时的处理有差异。复测时请核对 wheel 文件及其摘要。
仓库自带 MuJoCo 后端继续使用其 MuJoCo `3.3.7` 环境。两个 profile 应分别安装。

## 常驻设备上的一步

```python
import mujoco
from phymeo import MuJoCoTyxSolver, Stepper

model = mujoco.MjModel.from_xml_path("robot.xml")
with MuJoCoTyxSolver(model, nworld=1) as solver:
    state = solver.device_state()
    controls = solver.device_inputs()
    stepper = Stepper(solver, allow_unmeasured=True)
    result = stepper.step_device_frame(
        solver.model, state, controls, solver.model.timestep, substeps=4
    )
    counts = result.report.diagnostics()
    assert counts["accepted"] == 4 and counts["rejected"] == 0
```

帧内控制保持恒定，四个子步分别验证并提交。设备状态与控制缓冲可以跨帧复用。
读取 `result.report.resolve()` 会同步并返回最后一个子步的报告。`diagnostics()`
返回本次会话的累计计数。需要单帧统计时，取该帧前后两次计数之差。
需要主机快照时调用 `state.readback()`。
`allow_unmeasured=True` 明确接受结构检查，涵盖有限值、四元数、容量和时间推进；
物理残差在这里没有测量。多实例当前共同接受或拒绝一个子步。

安装后可通过 `python -m pytest tests/test_external_mujoco_tyx.py -q`
重测双实例控制、常规执行和 CUDA Graph 轨迹、检查点恢复、无效输入拒绝与重试。
