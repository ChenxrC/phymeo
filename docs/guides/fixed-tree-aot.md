# 固定树 CUDA AOT 的构建与严格消费

此接口将原 `DeviceTyx` 使用的真实固定树六核整步导出为原生 CUBIN，消费时直接通过 CUDA Driver 加载。它不是只读 JIT 缓存，也不使用缓存缺失时的补编译。现有 `DeviceTyx(precompile=...)` 行为保持不变；调用方显式选择 `ModelBundle.load()` 和 `AotDevice`。

## 支持范围

- 单个冻结 `Model`、一个 world、一个固定基座普通 R/P 标量关节树，1–32 个物理自由度；模型采用既有 `DeviceTyx` 的 CPU/FP64 作者声明，实际物理计算为 FP32。
- 保留完整质量、偏心惯量、重力、固定驱动增益、饱和、被动/子集/重排驱动映射、初态及原始物理求解门。沿用原内核中的数值顺序，不重新实现动力学。
- 必须显式选择 `joint_limits='metadata_only'`。本目标没有关节停止响应、接触、浮根、仿射树或延迟控制。声明的刚体/耦合接触不会被静默丢弃。
- 构建依赖 `tyx-compute==0.1.0a0`、提交 `99f6df7c0fd8fdeef77f97df83914da27b64b7ee`，以及与显式 `sm_XX` 目标一致的 NVIDIA CUDA 设备。消费者只需 Phymeo、NumPy 和系统 NVIDIA Driver，不需要 TYX、CUDA Python、NVRTC、MSVC、NVCC 或源码编译器。MUSA/其它架构没有冒充支持。
- CUBIN 只允许原生 ELF，不接受 PTX。目标架构必须精确匹配，失败时不会重编译或换后端。

## 公开显式入口

```python
from phymeo.sim._aot import export_model_bundle, ModelBundle, AotDevice

# 构建机：输出目录必须不存在。
built = export_model_bundle(model, "new-bundle", target="sm_89",
                            joint_limits="metadata_only")
manifest_sha256 = built.sha256

# 消费机：从可信交付记录取得 manifest_sha256。
bundle = ModelBundle.load("new-bundle", expected_sha256=manifest_sha256)
model = bundle.build_model()  # 不需要构建机原目录；重建完全相同的冻结声明
with AotDevice(model, bundle, joint_limits="metadata_only") as owner:
    frame = owner.advance(model.control().freeze(), 1 / 1024)
    assert owner.read_frame() is frame
    owner.reset()
```

`ModelBundle.load()` 在设备分配之前检查 schema、算法/精度/目标、字段与数组布局、有限尺寸、路径、每个文件 SHA256 和清单 SHA256，并拥有独立字节副本。更改磁盘文件或返回的 manifest 字典不会改变已加载包。`AotDevice` 再核冻结 Model 的物理指纹、build key、world、布局和初态；新进程可以重建内容相同的 Model，其新的 owner/model_id 不必等于构建进程。每个控制包必须属于消费时自己的 Model。

清单与文件散列是完整性绑定，不是数字签名。若不传独立可信 `expected_sha256`，同目录 sidecar 只能防意外损坏，不能认证恶意替换的发布者。不要执行不可信 CUBIN。

## 构建内容与状态发布

构建端通过 TYX 公开 `KernelFunction.prepare_cuda()` 获得每个实际内核的 CUBIN、symbol、启动维度、共享内存与展开 ABI。两组 bank 各保存原整步六次启动：全局候选、树 mechanics、solve、候选 FK、候选 energy、finalize。没有另写物理替代或省略原最终门。

缓冲按完整角色保存。常量、命令、两 bank 的状态/FK/energy 是真实初始化数据；临时 scratch 一律保存零。原全局未初始化的 inactive header 用初始 active header 替代，inactive tick/status 为零，避免导出不相关设备内存。构建不推进物理。

消费端每步执行同样六核，完成后核真实 acceptance 与 native solver code，再读取完整 q、qd、drive effort、generalized applied 与 tick。物理拒步需确认 candidate 完整状态没有改变，才报告 `KnownRejection`；未知 Driver/读回故障保留最后确认帧并要求 reset。reset 恢复整份初始缓冲，而不只是 q/v。此版没有 checkpoint 导入/跨 owner 恢复接口。

close 按真实分配释放。若 free/unload 失败，剩余句柄及 CUDA primary context 仍归原 owner，允许再次 `close()`；中途清理失败不会假报零资源。构造失败而清理也失败时，异常附 `aot_cleanup_owner` 可供显式重试。
