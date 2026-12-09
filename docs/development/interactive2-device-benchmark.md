# PR06-C 同设备、同输出基准

本文件在基准开跑前定义协议。实现为 `python -m phymeo.sim._device_benchmark`；本文没有测量结果，也不表示 PR06-C 已验收。

比较对象是同一个冻结 Model 经过旧 `compile_scene(backend=mode)` 的设备路径，以及新 `DeviceTyx(mode=mode)` 接口。`mode` 必须显式选择 `cuda` 或 `interpret`。两条路径在同一进程串行创建、运行并关闭，绝不以 HOST FP64 时间替代同设备对照，也不会在 CUDA 失败后降级。

## 固定输入与输出

使用随包 `sim/arm.urdf` 的两关节固定基座机械臂，world 17，初始 Q/V 均为零，重力 `(0,0,-9.81)`。PD 为 `kp=[10,10]`、`kd=[1,1]`，额定限幅 `[12,8]`；每步相同目标 `[0,0]`、目标速度 `[0,0]`、显式前馈 `[0.1,0.2]`。输入先由同一个 FP64 Model 冻结，两条设备路径均采用原生 FP32 动力学、`metadata_only` 关节限位语义和无接触模式。默认 `dt=1/1024`，同时记录请求值和实际 FP32 时间步。

每步都读取以下输出，而非只在新接口读回或只在旧接口末尾读回：

| 输出 | 原路径来源 | 新接口来源 | 对照方式 |
| --- | --- | --- | --- |
| q | checkpoint.position | DeviceFrame.q | FP32 完整数组逐位比较 |
| qd | checkpoint.velocity | DeviceFrame.qd | FP32 完整数组逐位比较 |
| drive_effort | checkpoint.applied_effort | DeviceFrame.drive_effort | FP32 完整数组逐位比较 |
| generalized_applied | checkpoint.generalized_applied | DeviceFrame.generalized_applied | FP32 完整数组逐位比较 |
| tick、time | 原 snapshot | DeviceFrame | INT64/FP64 完整序列逐位比较 |

`generalized_applied` 是原 checkpoint 的广义施力字段，包含驱动及其他施力，不改称接触力。两条入口都在每步做完整控制映射和上传。旧入口做 `set_controls → step → snapshot`；新入口的 `advance` 已经完成唯一一次完整 snapshot，基准不会为它重复下载。

两条路径写入相同形状、预先分配的轨迹数组。每轮结束比较整个序列并保存 SHA256、末帧和各字段最大绝对差；物理声明 identity 也必须一致。逐位不一致则整次结果失败，不以宽松误差代替同入口层级的输出合同。该对照检验接口是否保留同设备原始结果，不代替独立物理正确性验收。

## 5×1000 计时协议

默认五轮配对，每条入口每轮重新创建 owner，从同一初态开始，先预热 100 步，再测 1000 步。偶数轮交换入口先后顺序。每次只保留一个设备 owner，避免把两个常驻场景同时占用设备的行为混入结果。

构造和第一步时间分别记录。测量区间包含完整控制映射、上传、一次真实物理步、同步和完整输出读回，以及两边相同的轨迹写入。整块 1000 步只在首尾读时钟。计数器也只在区间前后读，不在每步轮询、哈希或打印。模型构建、owner 构造、warmup、计数器查询、输出比对、序列化和关闭不计入吞吐。

结果逐轮列出 `steps_per_s`、整块耗时、平均单步耗时和配对 `public_over_legacy_wall_ratio`。该比值大于 1 表示本次新接口耗时更多。汇总保留五个原始吞吐值及中位数、最小值、最大值，不根据五轮样本制造显著性结论。

这是带同步完整输出的端到端吞吐。它不是 kernel-only、异步常驻训练或零读回性能。100 步预热是本次固定协议，不自动证明机器已经达到热稳态。构造与首次运行的缓存状态记为未分类，共用可选 JIT cache，不清理缓存、不宣称冷启动、公平 AOT 对照或生成 AOT。

## 计数器与峰值可用性

每轮保留原始 `stats_before` / `stats_after`，并逐项计算累计计数差。D2H 使用所有实际 `*_downloaded_bytes` 分类之和，分类值同时保留，以免漏掉 tree state/status 下载。解释模式的 `*_host_read_bytes` 单独列出；解释模式的 D2H 零值不能转述为 CUDA 零传输。

`synchronizations` 是原实现显式记账的同步次数，不覆盖驱动或 `to_numpy` 内部未单独记账的同步。下载字节、内核提交和完成步数同样只描述现有计数器的范围。1000 个完成步、1000 个已接受世界步和零失败/拒绝步是该轮输出的必要条件。

峰值设备显存记录为 `null`，`peak_availability=not_sampled`。区间前后的 `device_owned_bytes` 是现有 owner 的存活缓冲区计数，不是峰值、进程 VRAM 或驱动总用量。若需要峰值，执行者应另做独立采样并记录工具、设备身份、进程范围、采样间隔和是否改变负载；采样会漏掉间隔内短峰，不能用端点最大值冒充真实峰值。本基准不在吞吐热循环启动额外采样器。

运行环境记录解释器、Python/平台版本、TYX distribution/direct URL、模型与资产指纹、脚本 SHA256 和 `CUDA_VISIBLE_DEVICES`。当前 stats 不提供物理 GPU UUID；需要硬件归属时，执行者另外绑定设备清单。解释模式只能说明 CPU interpreter 路径，不能作为 GPU 吞吐证据。

## 执行命令

在已安装项目与真实 TYX 依赖的授权解释器中执行，输出名称必须全新：

```powershell
python -m phymeo.sim._device_benchmark --mode cuda --repetitions 5 --steps 1000 --warmup 100 --output artifacts/interactive2-pr06c-cuda-01.json
```

解释模式是独立数据集：

```powershell
python -m phymeo.sim._device_benchmark --mode interpret --repetitions 5 --steps 1000 --warmup 100 --output artifacts/interactive2-pr06c-interpret-01.json
```

可先以 `--repetitions 1 --steps 2` 检查运行入口，但报告的 `full_5x1000_protocol` 会明确为 false，不能把它记成完整基准。可用 `--cache-root` 指定同一缓存目录；其现存内容不受本脚本清理。

旁边的 `.progress.jsonl` 在每条入口完成后保存真实结果。运行失败会保存失败类型、原因与已有事件，进程非零退出，不将完成前缀外推为 1000 步结果。JSON 与进度文件均拒绝覆盖旧文件。成功报告才包含通过逐位对照的吞吐汇总；未完成轮次不进入成功汇总。

### 独立的进程显存采样

五轮吞吐对照之后，单独测一次每入口 4 000 步、预热 100 步的完整读回，使用 Windows GPUProcessMemory 按实际 Python 进程及其 venv 启动器归集 DedicatedUsage 和 SharedUsage。连续记录采样时间和适配器，取观测最大值。此补测的预设回归条件为新旧入口的轨迹逐位一致、新入口每千步的已计数 D2H 和显式同步均不超过旧入口。它不设用户未指定的绝对速度门槛，吞吐采用上面的独立五轮测试。

## H06 同步物理步的尾延迟

加上 `--step-latency` 可保存每次完整输出交付的墙钟耗时，单位为纳秒。预热结束后开始计时，两条路径都包含控制上传、物理步、读回和应用输出写入。每条路径合并五轮共 5000 个样本，按从小到大第 4750 个样本报告 P95。记录时钟不引入额外的设备同步。

```console
python -m phymeo.sim._device_benchmark --mode cuda --step-latency --warmup 100 --steps 1000 --repetitions 5 --output artifacts/interactive2-reopened-20261207/cuda-latency-01.json
```

| 2026-12-07，同一台机器的 CUDA 固定树 | 旧编译入口 | 新场景入口 |
| --- | ---: | ---: |
| 5000 步合并 P95（ms） | 1.4196 | 1.6545 |
| 五轮吞吐中位数（步/s） | 909.90 | 790.92 |
| 5000 步已计数读回（字节） | 400000 | 400000 |
| 5000 步已计数同步（次） | 10000 | 10000 |

五对全轨迹的逐位比对全部通过。按预定的轮内配对口径，新入口吞吐降幅的中位数为 3.19%，前一次基准为 5.14%，分别落在 5% 建议预算的两侧。单独计算两列吞吐中位数的比值使用了不同的统计口径。CUDA Graph 重放故障和高置信度的进程显存峰值仍待验收。原始逐步样本及逐轮计数文件的 SHA-256 为 `bbea0d07014113cd1d7cadc39284ee4c0a04ed544a619adb74f4ccad05c07e90`。

## 12 月 8 日独立进程显存补测

分别用 `python -m phymeo.sim._device_benchmark --mode cuda --memory-route ROUTE --warmup 100 --steps 4000 --output NEW.json` 启动全新进程，ROUTE 分别为 `legacy_compile_scene` 和 `device_tyx`。两个进程使用同一 RTX 4060 Laptop GPU，资产、物理指纹、构建键和 4000 步输出轨迹的 SHA-256 均相同。每条路线记录 320000 B 设备读回、8000 次显式同步。

| 入口 | 匹配进程和适配器的样本 | 最大未观测间隔 | 专用显存观测峰值 | 共享显存观测峰值 |
| --- | ---: | ---: | ---: | ---: |
| 旧编译入口 | 11 | 0.432 s | 99,397,632 B | 77,594,624 B |
| 新场景入口 | 12 | 0.420 s | 99,397,632 B | 77,594,624 B |

两次采样的峰值相同；采样时间分辨率限制了对瞬时峰值的判断。前一节旧新单世界 API 尾延迟与三世界 Graph/direct 对照使用不同基线。

[独立进程报告及原始显存采样](evidence/interactive2-20261208/README.md)

## 固定树确认帧的打包开销

新 API 以前分别检查并打包关节位置、速度、驱动力与广义力。现在对等宽的固定树字段在 HOST 一次完成形状、有限性和精确 FP32 往返校验。遇到异宽数据或校验失败，逐字段路径继续给出原异常。每一步仍从原 checkpoint 读取全部物理输出。43 项测试覆盖物理、异常与数据所有权。

在同一设备按原协议复测五对，每轮预热 100 步、测量 1000 步，两路线所有步的输出均逐位一致。旧入口 P95 为 1.5424 ms，新入口为 1.5062 ms。每次调用真实同步，两个入口各计数 400000 B 读回、10000 次同步。配对墙时比中位数为 1.01117，折合新入口吞吐少约 1.10%，在建议的 5% 预算内。单轮有波动，这组测量支持同机同场景的预算判断。上一轮数据仍列在上文。

[五轮逐步样本和输入绑定](evidence/interactive2-20261208/pack-bench01.json.gz)
