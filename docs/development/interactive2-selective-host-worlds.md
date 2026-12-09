# H04：同一冻结 Model 的选择性 HOST 推进

公共入口为 `sim.solvers.SolverHostWorlds(model)`，也导出为
`sim.SolverHostWorlds(model)`。一个运行实例持有一个冻结 `Model`、一组完整
`State`/`Control` 布局、一个 runtime 身份与帧签发者，以及一个旧
`CompiledScene`。内部复用真实 HOST 世界分区；诊断明确写
`execution_backend="host-partitioned"`，没有设备融合批执行或 GPU 吞吐承诺。
未构造每世界独立的公共 solver，也不通过推进后回滚来模拟跳过。

```python
from phymeo import sim

builder = sim.ModelBuilder(world_keys=(4096, 17, 91))
handles = {
    key: builder.add_urdf("arm.urdf", name="arm", world=key)
    for key in builder.world_keys
}
model = builder.finalize()
control = model.control()
a, out = model.state(), model.state()

with sim.solvers.SolverHostWorlds(model) as solver:
    receipt = solver.step_worlds(a, out, control, 0.001, worlds=(17,))
    if any(receipt.accepted):
        a, out = out, a
    if any(receipt.reset_required):
        a, out = solver.reset(), model.state()
```

世界键是稳定稀疏键，不是数组下标。返回顺序和 Q/V/D 切片遵循
`Model.world_keys`；上例为 `(4096,17,91)`，不受旧编译器内部按键排序影响。
`worlds=None` 与 `step(...)` 推进全部世界；空选择不调用物理，不转移输入授权。
重复、未知、布尔或非整数世界键在物理调用之前拒绝。

每个实际分派的选中世界只调用一次真实旧场景 `.step`。未选世界不推进、不读回、不替换
原生持有的控制，状态、时间、stamp、已应用控制与载荷历史均保留。应用层可以
先修改未选世界的 `Control`；修改要等该世界被选择后才送入物理。
控制包的全局身份和布局必须匹配，数值校验先切实例局部 D，再检查有限性及
额定上限；不会为每个选中世界复制扫描整个数值控制包。

逐世界回执与恢复规则：

- 完整确认的世界为 `FULL_FRAME`；本次异常前后完整原生观测完全不变，才记
  `REJECTED` 并继续后面的选中世界。可以只补这个已确认未推进的世界。
- 未分派的世界为 `NOT_ATTEMPTED`。有任何已确认提交，`out` 就包含完整的
  混合确认帧并成为唯一合法下一输入。因此换缓冲条件是 `any(receipt.accepted)`，
  不能只判断总体 `ACCEPTED`；正常的局部推进也会返回总体 `PARTIAL`。
- 每次真实调用之前对比保留的完整原生观测，包括命令和载荷历史，不能仅比较
  q/v 或 tick。额外原生推进或同钟历史变化会在进入该世界物理之前停止分派。
- 每次真实调用后立即核验预期 tick/time，以及完整 q/v/drive/contact 的 FP64、
  维度和有限性，再分派下一个世界。回读失败或进度不确定为 `UNKNOWN`，保留
  已确认的前序提交，停止后续分派，全模型必须 reset。未知进度不推定为零。
- `reset()` 重建全部原生世界并校验冻结初态，每世界 generation 加一、tick/epoch
  清零，返回新的合法输入。局部 reset 暂不支持。旧 generation、跨 runtime、
  跨 Model、失效输入和复制得到的 State 都不能获得推进授权。

当前支持 CPU/FP64、每世界恰好一个非空固定根标量关节机器人，使用现有 HOST
资产与位置边界限制；允许 D 子集、重排和零驱动。附加刚体、相互作用 pair、
浮根及跨世界相互作用不在此入口范围。`require_all=True` 在分配物理之前拒绝。
这项工作未把训练环境整体迁移到新公共运行时。

## 验收与旧行为对照

`tests/sim_v1/test_host_worlds.py` 使用一个冻结三世界 Model、同名资产和一个
统一控制。旧真实数值检查触发中间世界关节速度拒步：
`[10,10,10] → [11,10,11] → 只补17 → [11,11,11]`。
测试独立保存完整原生观测字段，并记录实际旧 `.step` 次数，检查未选世界的
状态、时间、控制和载荷历史、stamp 与原生实例身份；覆盖键、空选择、reset、
跨运行抢绑、原生额外推进及真实推进后损坏回读。

旧 `CompiledScene.step()` 的停止顺序和全 reset 合同保持原样：
`tests/sim_v1/test_host_batch_adapter.py::test_v12_real_old_three_world_failure_preserves_attempt_order_and_requires_full_reset`
继续要求 `[10,10,10] → [11,10,10]`，只尝试前两个世界，禁止局部恢复，完整
reset 后恢复正常。这是旧行为回归，不把旧结果冒充选择性执行。

父进程已串行执行的首版证据（2026-12-08）：

- `artifacts/interactive2-overnight-20261208/h04-01.log`：11 passed，1 warning，1.32 s。
  warning 来自刻意修改返回数组头部的隔离性测试。
- `artifacts/interactive2-overnight-20261208/h04-legacy01.log`：30 passed，4 deselected，4.38 s。

这两份日志早于本轮新增的跨运行抢绑、原生 pre/post 核验和局部控制包负例，
不能作为这些新增检查已通过的证据。作者仅编辑与静态审阅；复验交父进程串行执行：

```powershell
python -m pytest tests/sim_v1/test_host_worlds.py tests/sim_v1/test_host_batch_adapter.py tests/sim_v1/test_host_robot_adapter.py -q
```

其中回读损坏测试仍调用真实物理一次，只篡改后续观测返回；它验证发布/停止
分派边界，不证明任意底层内存故障均可检测。未知进度明确要求全 reset。

12 月 8 日最终复验：三份测试共 62 项通过，包含本接口的 33 项、既有 HostBatch 与 HostRobot 行为。另一次既有独立世界与编译器回归 30 项通过。新增用例覆盖真实原生入态偏差、回读失败后停止后续分派、跨运行状态争用及未选世界控制隔离。专项运行命令为 `python -m pytest -q tests/sim_v1/test_host_worlds.py tests/sim_v1/test_host_batch_adapter.py tests/sim_v1/test_host_robot_adapter.py`。另可通过 `phymeo.solvers.SolverHostWorlds` 访问同一类型。
