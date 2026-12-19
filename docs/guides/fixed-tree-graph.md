# 固定树 CUDA Graph 接口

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
