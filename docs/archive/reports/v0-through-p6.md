# 从原型到 P6 的阶段性验收

以下内容摘自提交 `07e1af94` 的项目首页，链接已按归档目录调整。各项测试数量和精度结果仅适用于当时的实现。

上一轮基础开发已收口：交付分支 `codex/architecture-v0` 完成计划 Task 1–15。Task 16 的原始 tyx 刚体原型可在[原型 PR #1](https://github.com/ChenxrC/phymeo/pull/1) 中查阅；本分支已选择性修复并验证刚体预测，整分支独立审阅及问题修复已完成。

刚柔场景目标已完成验收：**一个可重复验证的刚柔双向交互场景**。`codex/rigid-cloth-coupling` 分支提供布片与动态球接触、联合回滚、双向/单向对照、离线回放及实际 tyx CUDA 路径。见[场景与验收设计](../../archive/specs/2026-10-27-rigid-cloth-coupling-design.md)、[七个里程碑](../../archive/plans/2026-10-27-rigid-cloth-coupling.md)与[逐项验收证据](../../benchmarks/rigid-cloth-acceptance.md)。这只表示所述固定场景完成，不代表整个目标架构已实现。

P1/P2 已在 `codex/p1-p2-runtime` 完成：类型/历史合同、世界点端口、统一阶段运行器和 NumPy/tyx 刚柔迁移通过验收。修复后实际 CUDA 全回归 831 项；CPU/CUDA 各 240 帧、960 个审计子步，22 个数组分别与旧同后端参考完全一致。见[逐项验收与后续](../../benchmarks/p1-p2-acceptance.md)、[完整实验](../../benchmarks/p1-p2-runtime.md)和[接入合同](../../development/runtime-contracts.md)。

P3–P5 已实现固定基座关节树、受限 StVK 四面体材料及机器人—布料—软体 CPU 双向组合。五组完整场景与重复的287个数组完全一致；S4布料/软体分别发生235/207个接触子步，见[真实回放](../../demos/articulated.html)与[物理报告](../../benchmarks/p5-coupling.md)。审阅修复后实际CUDA回归1138项通过，两个独立CPU环境各1014项通过；最终性能观测和工程验收见[逐项验收](../../benchmarks/p3-p5-acceptance.md)。

P6 已接通新机器人、布料、体积材料与联合接触的真实 tyx 路径：状态容器保留 FP64，设备算术明确为 FP32；完整S2/S3/S4 CUDA与FP64对照、186数组精确重复、工程套件、独立审阅修复及180步正式串行性能均通过，证据检查点CI成功。见[P6 验收记录](../../benchmarks/p6-acceptance.md)与[运行说明](../../development/p6-device-chain.md)。P6最终汇总提交核验后继续 P6.5 双臂递布，现有球接触案例不能证明夹爪、摩擦或复杂联合碰撞已支持。

独立整分支审阅发现的一个速度重建问题已修复。最终版本六组 CPU 与三组设备实验共 **9,600 个子步全部通过**；CPU 和 CUDA 各两次 240 帧的 22 个数值数组均逐元素一致。CUDA 与同顺序参考的球/布最大位置差为 **0.111/0.020 mm**，低于 2 mm 门槛。[离线回放](../../demos/rigid-cloth.html)与[完整报告](../../benchmarks/rigid-cloth.md)均来自修复版；半步长实验仍显示约 0.145 m 的球轨迹差，保留时间步敏感性限制。
