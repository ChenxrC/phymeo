# tyx-core-solver 求解内核

`from phymeo import MuJoCoTyxSolver, Stepper` 适用于从 `mujoco.MjModel`
构造的模型。Phymeo 负责准备状态、绑定控制和提交 GPU 步进。
碰撞检测、约束构建、动力学与时间积分的实现在 `src/mujoco_tyx/`，
随 Phymeo 源码和 wheel 交付。下游仍可直接 `import mujoco_tyx`。

读取模型初态和调用 `model.kinematics(name)` 进行正运动学预览属于公共模型层。
`mujoco_tyx` 按访问的符号加载实现，因此预览可以使用共享类型和运动学函数，
原生 PhyCore CUDA 也可以完成绑定和步进，而动力学入口在使用
`mujoco_tyx.step` 等函数时才加载。

## 环境

在新的 Python 环境中，从仓库根目录运行以下命令。将两个 wheel 路径换成本地文件，
并确保 NVIDIA 驱动可用。依赖清单指定 MuJoCo `3.8.0` 并安装 TYX 的 CUDA 运行依赖。

```sh
python -m pip install -r requirements/tyx-core-solver.txt dist/phymeo-0.1.0a0-py3-none-any.whl /path/to/tyx_compute-0.2.0a1-25cpuwhile-py3-none-any.whl
```

通用 Python wheel 将清单安装在当前虚拟环境的
`share/phymeo/requirements/tyx-core-solver.txt`。P2PE 产品使用的平台 wheel
将同一份清单放在 Python 包内，可通过
`importlib.resources.files("phymeo").joinpath("requirements/tyx-core-solver.txt")` 读取。

旧版独立的 `mujoco-tyx` wheel 与新版 Phymeo 提供同一个导入目录。迁移已有环境时，
先卸载旧 wheel，再安装或重新安装新版 Phymeo。下表记录求解源码的来源和配套运行时。

| 发行包构建 | SHA-256 |
|---|---|
| `mujoco_tyx-3.8.0.3+tyx.1-24cpustep` | `7f4d8aa4e3ebace4002479a500093b266d276a458f26921cbaeb1e7638376531` |
| `tyx_compute-0.2.0a1-25cpuwhile` | `98be6a2dd5e2bf252c6c9a5bf310ae1e6785e903667e751486377ad5b877f302` |

同版本号的较早构建 `23dispatch` 对零约束容量（`njmax == 0`）的处理有差异。
仓库中面向 MuJoCo `3.3.7` 的后端使用独立环境。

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

安装后可通过 `python -m pytest tests/archive/test_external_mujoco_tyx.py -q`
重测双实例控制、常规执行和 CUDA Graph 轨迹、检查点恢复、无效输入拒绝与重试。
独立 wheel 与随包内核在同一 GPU 上的精度和时间对照见 [26 个案例回放结果](../benchmarks/tyx-core-solver-bundled.md)。
