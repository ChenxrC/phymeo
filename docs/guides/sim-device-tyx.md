# TYX 设备绑定与测量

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
