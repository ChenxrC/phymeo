# H06：固定树整步 CUDA Graph 的限定接口与配对验证

这一路线把既有 `TyxWorldBatch` 的真实固定树物理候选阶段捕获为原生 CUDA Graph。它使用旧 TYX 的公开 `Graph(mode="cuda")`，并明确拒绝 launch-list 回退。它不是 MuJoCo 3.8 / `25cpuwhile` 的 Graph 接口，也不代表任意 `sim.State`、接触场景、MUSA 或 AOT 已获验收。

## 范围与使用

`phymeo.sim.DeviceGraphBatch` 接受一个非空 `tuple[Model, ...]`。每个模型含一个固定基座 R/P 树，各世界键互异。模型与控制使用 `ModelBuilder.finalize()` 和 `model.control()` 构造。这个 FP32 设备配置支持无接触的关节步进，要求显式选择 `joint_limits="metadata_only"`；限位只用于导入检查。

```python
from phymeo.sim import DeviceGraphBatch

with DeviceGraphBatch(models, timestep=1 / 1024,
                      joint_limits="metadata_only", execution="graph") as batch:
    receipt = batch.advance(controls_by_world)
    frames = receipt.frames
    saved = batch.checkpoint()
    batch.advance(controls_by_world)
    restored = batch.restore(saved)
```

`execution="direct"` 使用同一组模型、控制降维、原生物理 kernel、确认帧读回与发布规则，供配对验证。默认 `execution="graph"` 要求真实 CUDA。构造时分别捕获两个 bank 方向，固定有效 FP32 步长；捕获本身不推进状态。每个图包含原来的质量/偏置、驱动响应、候选 FK、能量与接收门；控制上传、同步、状态读回及 HOST 发布位于图外。

`advance` 返回逐世界接收标志与只读 `DeviceFrame`。单世界物理拒绝保留该世界上一确认帧，其他世界继续。`require_all=True` 使用既有整批不提交语义。设备提交或发布验证异常将 owner 标为需要 reset；`read_frames()` 仍只返回最后确认帧。`reset()` 从冻结 Model 重建，不以候选数据作为新初态。

## Checkpoint 的资格与完整性

Checkpoint 是 HOST 完整读回，覆盖物理状态、当前控制、延迟历史及确认帧时钟。只有同 owner、同 generation 签发的原对象可恢复：弱引用登记不强持有用户已释放的历史；完整内容指纹涵盖所有嵌套字段。`dataclasses.replace` 或复制对象不取得恢复资格，修改时间或控制/历史在设备写回前拒绝。成功 restore 增加 generation，旧代 checkpoint 全部失效；图仍指向原先两套持久 bank，无重新捕获。

## 专项验证命令

下列命令由串行执行 owner 运行；作者仅提供源码，不把未运行条目写为通过。

```text
python -m pytest tests/scale/test_resident_tree_graph.py --require-tyx --tyx-mode cuda -q
python -m pytest tests/sim_v1/test_device_graph.py tests/sim_v1/test_device_graph_checkpoint.py tests/sim_v1/test_device_graph_benchmark.py tests/sim_v1/test_device_graph_memory.py --require-tyx --tyx-mode cuda -q
```

已有父执行记录 `graph-02`：底层 6 项真实 CUDA 测试通过，耗时 9.37 s。它包含全部物理候选 kernel 捕获、双 bank、多世界局部真实失败、邻世界推进、原输入保留、干净重试与 direct 逐字段一致。上层及新增签发/采样测试应引用其后独立执行记录，不能套用这 6 项的结果。

## 同输出配对基准和显存

小协议预检：

```text
python -m phymeo.sim._device_graph_benchmark --steps 4 --warmup 2 --repetitions 1 --checkpoint-repetitions 2 --wddm-memory --output NEW-smoke.json
```

正式单命令：

```text
python -m phymeo.sim._device_graph_benchmark --steps 1000 --warmup 100 --repetitions 5 --checkpoint-repetitions 10 --wddm-memory --memory-period 0.25 --output NEW-graph-direct.json
```

固定三个世界 17 / 42 / 91，使用包内 `arm.urdf` 与明确不同的前馈控制。每对交替 direct/graph 顺序，每条独立构造 owner。每次计时包含真实一步、三世界完整 q / qd / drive_effort / generalized_applied 的读回，以及相同应用数组写入。保存所有步耗时和 nearest-rank P95；只有全部 ticks / time / 四字段逐位一致才形成配对吞吐结论。图实际 replay 次数须等于测量步数。Checkpoint 保存/恢复另计时，不混入一步 P95；其额外重放资格检查成本和传输计数单列。

输出为排他新文件，保留失败前缀：

- `NEW-graph-direct.json`：协议、来源、物理逐位比较、逐步耗时、计数、checkpoint 计时和 WDDM 汇总。
- `NEW-graph-direct.json.progress.jsonl`：实际 PID、owner/测量窗口起止、逐条路线结果。
- `NEW-graph-direct.json.memory.jsonl`：隐藏 PowerShell 子进程的原始 CIM 查询记录。

采样复用渲染 R4 的 `Win32_PerfFormattedData_GPUPerformanceCounters_GPUProcessMemory` 机制，但以本次 Python 的实际 PID 和 `cuDeviceGetLuid(0)` 对齐 TYX 默认设备 0。不会从整卡占用反推本进程。各查询保留开始/结束毫秒时间戳，只统计完整落在测量窗口内的匹配记录，跨边界查询排除。报告实际样本数、最大相邻间隔和包含两端的最大未观察空档；缺 LUID、权限错误或无匹配样本均为不可测，不能记零。

专用/共享数字是 **WDDM 离散采样观测最大值**，不是分配器精确峰值；实际 CIM 刷新及查询成本可能远大于请求的 0.25 s。所有 route 在同一进程内，驱动缓存及此前图的残留分配也可能贡献，不能解释为单独 Graph 对象占用。CIM 并发的 HOST 调度成本包含在两种路线的端到端时间里。未做 NVML 交叉验证。工具同时保留设备自有 buffer payload 字节，但不将其当作进程显存。

原建议预算仍为配对吞吐降幅 5%、进程显存观测增加 10%，不修改以往测量和预算，不新增绝对速度 SLA。观测样本满足 10% 只能表示该采样证据满足，`exact_peak_budget_verified` 恒为 false。原始样本与进度文件均记录 SHA256，复核可重新按同窗口计算。

## 12 月 8 日实测

RTX 4060 Laptop GPU，TYX 固定版本 99f6df7，三个异构控制的固定树世界。每轮预热 100 步、测量 1000 步，交替顺序，共五对。每一步的关节位置、速度、驱动力、广义力、tick 与时间均逐位相同。

| 路径 | 五轮吞吐中位数（步/s） | 全测量步 P95（ms） | 每千步显式同步 | 每千步计数读回 |
| --- | ---: | ---: | ---: | ---: |
| 逐 kernel 提交 | 780.29 | 1.7695 | 2000 | 240000 B |
| 原生 CUDA Graph | 927.59 | 1.2678 | 2000 | 240000 B |

按同一轮配对计算的吞吐增幅中位数为 38.54%。五对窗口的 WDDM 进程专用显存观测峰值均为 99,397,632 B。采样可能遗漏短暂峰值，见原始时间戳。固定树原执行路径、事务、接触及浮根仿射步进的 CUDA 回归共 92 项通过。

[原始测量、逐步耗时与原始采样](evidence/interactive2-20261208/README.md)
