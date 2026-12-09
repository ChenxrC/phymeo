# H08：固定树 CUDA AOT 的构建与严格消费

此接口将原 `DeviceTyx` 使用的真实固定树六核整步导出为原生 CUBIN，消费时直接通过 CUDA Driver 加载。它不是只读 JIT 缓存，也不使用缓存缺失时的补编译。现有 `DeviceTyx(precompile=...)` 行为保持不变；调用方显式选择 `ModelBundle.load()` 和 `AotDevice`。

## 本次支持范围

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

## 可复现的源码外长轨迹

构建机使用包内真实 `arm.urdf`（两关节 R/P），输出每步全部四个 FP32 字段的散列与时钟。目录/报告均须使用新路径：

```text
python -m phymeo.sim._aot_smoke export --bundle NEW_BUNDLE --target sm_89 --output NEW_REFERENCE.json --steps 1000
```

独立仅安装同一 wheel 与 NumPy 的环境，从源码目录外执行：

```text
python -I -m phymeo.sim._aot_smoke consume --bundle BUNDLE --reference REFERENCE.json --expected-sha256 MANIFEST_SHA --require-no-tyx --output NEW_CONSUMER.json --steps 1000
```

消费入口确认 TYX 未安装，禁止导入 TYX/NVRTC/编译器模块、禁止子进程及 NVRTC/JIT linker DLL；随后只加载 CUBIN。逐步核四字段、tick、累计有效 FP32 步长时钟与构建机原 `DeviceTyx` 相同，并核 reset 后首步重放和关闭资源归零。报告明确它是 Driver AOT，而不是已安装 TYX 的 read-only-cache 模式。

聚焦节点：

```text
python -m pytest tests/sim_v1/test_aot_bundle.py -q
python -m pytest tests/sim_v1/test_aot_device.py --tyx-mode cuda --require-tyx -q
```

第二组自动启动 `-I` 新进程并禁止编译，但测试环境中 TYX 可能仍安装；最终无 TYX 独立 wheel 消费必须另用上面的 `--require-no-tyx` 命令，不把两种证据混写。

## 实测记录

实现者只作者源码；串行验证由集成者执行。首轮 HOST 清单检查 15 项通过。首次 GPU 在读取构建依赖元数据时失败，原因是发行名应为 `tyx-compute` 而非导入名 `tyx`；已按实际 METADATA 与 direct_url 原文修正。随后在全新独立环境安装同一 wheel 和 NumPy，移除进程可见的工具链路径，只用 CUDA Driver 加载已搬迁的 SM89 模型包。1000 步的四个字段逐位通过；重置后首步一致，关闭时设备分配和加载模块归零。[完整结果和可下载包](interactive2-scene-acceptance.md)


### v2 可搬迁 Model 重建

新导出使用 `phymeo-fixed-tree-aot-v2`，额外绑定原 self-contained URDF 字节、source 声明、源文件 SHA256、record identity、导入选项、驱动 Q/V 映射、实例名、放置、初态和驱动参数。导出时必须还能读到与冻结记录 SHA 相同的源文件；碰撞外部资源依赖及非 URDF 导入在此可搬迁子集明确拒绝。

`bundle.build_model()` 从包内已拥有的源字节在临时数据目录进行真实 URDF 解析，恢复清单绑定的原 source 字符串作为 provenance（绝不打开该旧路径），通过既有 builder 冻结，再逐项核 record identity 与原 Model fingerprint/build key。它不把定位符之外的物理数据、资源、选项差异归一化。新文件同名但质量或驱动数值改变，即使文件散列和清单 sidecar 被一并改写，也不能重建旧物理身份；独立可信 manifest 散列仍应由交付记录提供。

旧 v1 包仍可 `load` 后配原冻结 Model 执行，但不声称具有未保存的 portable authoring。v2 的消费 CLI 自动调用 `build_model()`；无需手工修改 source 或保留构建树。

父线程已确认首版真实 CUDA 1000 步专测通过，含新进程编译禁用与四字段逐步一致。搬迁扩展另有 HOST 正/负控，等待新的源码外 wheel 实测；先前发行名错误与作者写入引号造成的 SyntaxError 仍保留原始证据。
