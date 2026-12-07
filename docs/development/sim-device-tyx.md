# PR06-A/C：显式 TYX 设备绑定与测量入口

本页对应 `phymeo.sim._device_tyx.DeviceTyx` 和可执行模块
`phymeo.sim._device_smoke`。本次作者仅进行了文本检查和编写；运行结果须以主任务实际
生成的 pytest 输出与 smoke JSON 为准。历史 resident 接触验收不能替代本次绑定验收。

## 当前可运行合同

```python
from phymeo import sim
from phymeo.sim._device_tyx import DeviceTyx

builder = sim.ModelBuilder(world_key=17)
arm = builder.add_urdf("arm.urdf")
builder.set_drive(arm, kp=[10, 10], kd=[1, 1], effort_limit=[12, 8])
model = builder.finalize()
control = model.control()
control.set_joint_targets(arm, q=[0, 0], feedforward=[0.1, 0.2])
with DeviceTyx(model, mode="cuda", joint_limits="metadata_only",
               cache_root="artifacts/device-tyx/cache/cuda") as device:
    initial = device.read_frame()
    frame = device.advance(control.freeze(), 1 / 1024)
    assert frame.tick == initial.tick + 1
    assert frame.q.dtype.name == "float32"
```

这是单世界、单个固定基座普通标量 R/P articulation 的独立接口。它使用现有
`CompiledScene -> TyxWorldBatch`，不把 CPU `sim.State` 改成设备数组。建模输入仍是
FP64；动力学和 frame 中 q/qd/effort 是真实 FP32，原始几何锚点保留 FP64。
每次数组读取产生独立只读 header；改 shape/dtype 不会污染之后的读取。
placement、D 子集/重排和被动关节映射复用 `_host_common.prepare_host`。
只接受其现有精确类型与标量布局；不把 floating、mimic、刚体或多世界悄悄降级。
底层 compiler 对碰撞几何/容量的限制仍适用，即使这里没有接触对。

必须显式指定 `mode="interpret"` 或 `"cuda"`。interpret 是 CPU 解释执行。
MUSA、cpu_cpp、cpu_llvm、FP64、接触和 AOT 在此绑定中均拒绝；JIT 缓存目录不是 AOT。
本绑定没有 joint-stop law，**默认 `joint_limits="enforce"` 会拒绝构建**；只有显式
`"metadata_only"` 才允许使用已有 resident 物理。URDF 初态/控制目标验证仍检查声明
限位，但未来运动越界不会获得 HOST 的位置限位拒步语义。禁止据此宣称“同一有界
求解器仅换设备”。冻结 PD 增益和额定 cap 沿用原实现；逐命令更改 cap 在上传前拒绝。

`advance` 持同一个锁，上传完整控制，仅调用一次原 step，核对完整原始 checkpoint、
tick 和有效时间后才替换最后确认帧。requested dt 转成 FP32 后必须仍是有限正值；
时钟累加有效值，并同时记录两者。`KnownRejection` 仅用于原 all-False、无需恢复且
完整物理读回未变；其他已进入运行时的异常沿用 `PhysicsStepFailure` 并锁定 owner。
若原 mask 已证明接受而读回失败，保留 `accepted_worlds={world: True}`，不谎称回滚。
`read_frame()` 返回最后确认帧，失败后可能已经不是当前物理状态，必须同时检查
`needs_reset`。`reset()` 关闭并重建运行时，核对初态和 step zero 后增加 generation。
失败重置不替换旧确认帧；`close()` 可重复调用，清理失败也允许重试。

## 本机 profile 与复现命令

2026-12-07 只读库存确认：主目录 `.venv` 为 CPython 3.12.14，安装了
`tyx-compute==0.1.0a0`，`direct_url.json` 指向
`99f6df7c0fd8fdeef77f97df83914da27b64b7ee`，与 `requirements/tyx.txt` 一致。
CUDA 包为 cuda-python/bindings 12.9.10、pathfinder 1.8.4、runtime-cu12 12.9.79。
`.venv-py311` 是 3.11.15，但此时文本库存未发现 TYX。未在此作者任务查询 GPU
型号/驱动或启动运行时。下面命令由统一执行者串行运行，明确使用当前隔离源码。

```powershell
Set-Location C:/Users/38347/.codex/worktrees/dev-exp-validation/phymeo
$devicePython = 'C:/Users/38347/Documents/ChatGPT/phymeo/.venv/Scripts/python.exe'
$env:PYTHONPATH = (Resolve-Path ./src).Path
$deviceTmp = Join-Path (Get-Location) 'artifacts/tmp'
New-Item -ItemType Directory -Force -Path $deviceTmp | Out-Null
$env:TEMP = $deviceTmp
$env:TMP = $deviceTmp
& $devicePython -m pytest tests/sim_v1/test_device_tyx.py -m 'not tyx' -q
& $devicePython -m pytest tests/sim_v1/test_device_tyx.py --require-tyx --tyx-mode interpret -q
& $devicePython -m phymeo.sim._device_smoke --mode interpret --compare-host --steps 4 --cache-root artifacts/device-tyx/cache/interpret --output artifacts/device-tyx/interpret-smoke.json
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
& $devicePython -m pytest tests/sim_v1/test_device_tyx.py --require-tyx --tyx-mode cuda -q
& $devicePython -m phymeo.sim._device_smoke --mode cuda --compare-host --steps 4 --cache-root artifacts/device-tyx/cache/cuda --output artifacts/device-tyx/cuda-smoke.json
```

不要因 CUDA 失败改用 interpret 后保留原 CUDA 标签。保留非零退出码和异常；JSON 只在
所有检查成功后写入。测试中一自由度质量 2 kg、1 N 外驱使用独立公式
`v_k=k*h/2, q_k=k*(k+1)*h²/4`，不是另一个求解器的自我比对。
smoke 使用包内真实两关节 URDF 和弱驱动，按同一有效 dt 对照原 HOST，另外核对 reset。

如需干净环境，应建立单独 Python 3.11/3.12 venv 后分别安装：

```powershell
& $cleanDevicePython -m pip install --require-hashes -r requirements/tyx-cuda.lock
& $cleanDevicePython -m pip install -r requirements/tyx.txt
& $cleanDevicePython -m pip install -e . 'pytest>=8,<10'
```

其中 `$cleanDevicePython` 是执行者已建立的新环境解释器绝对路径；TYX 的 git 安装
需要已有授权 SSH 访问。不要把 `requirements/tyx-core-solver.txt`（0.2.0a1/25cpuwhile
及 MuJoCo 3.8.0）或 PhySolve a8 profile 混装到这一旧 resident pin 环境。

## V06-C 的实际测量范围

smoke JSON 保存解释器、源码模块路径、TYX distribution/direct URL、模型/资产摘要、
mode、步长和最终真实状态。构建时间含首次 runtime 导入；首次 advance 与后续 advance
分开。后续时间含控制上传、原 step、同步和完整读回，不含 authoring、warmup、HOST
对照和 JSON 写出。计数差仅来自已存在的 instrumented counter，保留最后绝对 stats。
`device_owned_bytes` 只计该实现持有的设备内存，不等于进程总显存。

默认 1 次 warmup + 4 次测量是低成本正确性 smoke，median/p95 仅为这些样本的描述。
扩展可用 `--warmup 4 --steps 128`，但须先确认该轨迹仍在适用域内；不能外推训练、
批量机器人、Newton 对比或不同接触法吞吐。cache 状态标为 `unclassified`，不会凭
路径存在与否宣称冷启动。不同 profile 不应共用性能表；每行须有真实 JSON 和设备记录。

| 路线 | 输入/编译 | 实际执行与精度 | 此次绑定/验收边界 |
|---|---|---|---|
| 新 `DeviceTyx` | 冻结普通固定 R/P Model，旧 CompiledScene JIT | interpret 或 CUDA，FP32 动力学+原 FP64 anchor | 一个世界，无接触、无 joint stop；新测试/命令，结果待主任务填写 |
| 现有 `CompiledScene` TYX | ArticulationWorld/SceneDeclaration | 普通/affine/floating 等已有 lowering，真实支持范围由 scene_capabilities 决定 | 接触默认 host_patch；未自动纳入新绑定 |
| 现有 MuJoCo-TYX | CPU MuJoCo 模型编译和原 native runtime | 另一套 primitive/约束求解；需其独立 profile | 不把 Model/URDF 标成已支持的 MJCF backend；本次不测试 |
| PhySolve | 独立 frontend profile + hash 验证 native Host/6 CUBIN payload | 对应已授权 artifact 的原生路径 | JIT cache 不能代替其 artifact；本次不重编译、不宣称 AOT 可用 |
| MUSA | 需原生 MCC/profile/设备路径 | 本绑定没有这种 mode | 明确拒绝，未测；不能借 CUDA 结果外推 |

本表是能力与证据边界，不填猜测性能数字。路径依据：
`builders/scene_compiler.py`、`backends/tyx_world_batch.py`、
`backends/physolve_payload.py`、`requirements/physolve-runtime-a8.txt`、
[MuJoCo-TYX 设备输入合同](mujoco-tyx-device-controls.md)。

## V20 的一个真实设备接触候选路径

后续可沿现有 `TyxWorldBatch.prepare_contacts(..., narrow_phase="device_patch")`
做一世界 slider 对有限 support。现有直接验收入口已经是完整可运行案例：

```powershell
& $devicePython -m pytest tests/scale/test_resident_device_contacts.py::test_default_host_and_device_same_input_and_independent_slider --require-tyx --tyx-mode cuda -q
```

该用例按相同入步状态对照 host_patch/device_patch，三步真实受载运动与独立接触公式，
并证实 device_patch 不调用 HOST patch 搜索。它是旧路径验证，**不等于新 Model 接口
已经支持 V20**。要接入新 API，必须显式传递原 collision model、bindings、完整 pair
材料映射及容量，并保留同次入步 epoch/bank/tick/shape version 的 source 证据。
不能调用当前 `CompiledScene` 默认 contacts 后改一个标签冒充 device_patch。

当前 device_patch 实际是 TYX broad/narrow phase + HOST 材料点检查和 Jacobian 力矩
装配 + TYX 完整动力学；并非全设备受力装配。候选先限凸体有限支撑，采样
`discrete_entry`；不许外推 mesh/柔性/CCD。结果必须读取同一 accepted mask 对应的
`last_accepted[world]` 的 entry/accepted state、`law_wrench_fp64` 与 query 差分；旧
收据不得当作被拒本步的新结果。失败不得截断站点或回落 HOST。接口和历史证据见
[resident 设备接触边界](resident-device-contact.md)。
