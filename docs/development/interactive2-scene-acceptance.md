# 场景接口最后三项验收

本批从同一个 `sim.ModelBuilder.finalize()` 入口验证了三类需求。实施台账现有 32/32 个任务完成，33/33 个计划用例在各自声明的范围通过。应用可按数据要去哪里、模型要在哪里部署、以及是否存在接触来选择接口。[完整实施台账](interactive2-implementation-tracker.xlsx)

| 要做什么 | 从哪里开始 | 本机实测范围 |
| --- | --- | --- |
| 训练或渲染模块在 CUDA 上读取最新物理状态 | [AsyncDeviceTyx](interactive2-async-device.md) | 单世界、单固定基 R/P 树。提交后可安排 HOST 工作；等待只读 20 B 状态信息。消费者在自己指定的流上借用只读设备视图，释放前禁止复用状态缓冲。 |
| 给只有驱动的机器分发可执行模型 | [ModelBundle 和 AotDevice](interactive2-h08-fixed-tree-aot.md) | 自包含 URDF、无接触固定树、FP32、`sm_89`。物理模型、编译产物与指纹随包分发。独立环境安装 Phymeo 和 NumPy，搬迁后加载，1000 步与构建端逐位一致。 |
| 两台机器人与运动物体在同一世界相互施力 | [SolverInteractionModel](interactive2-interaction-model.md) | CPU、TYX 解释和 CUDA 都运行了浮根反作用、双 URDF 操作同一箱体、离地球落地起载。受载点闭环在 CPU 通过，TYX 对 equality 约束明确拒绝。 |

异步和 AOT 两个入口均须显式选择 `joint_limits="metadata_only"`。它们共用现有固定树动力学。原生多物体入口使用 MuJoCo 的软接触律，在试件中允许有限顺应压入。本轮设备实测为 RTX 4060 Laptop GPU。

## 下载并复现模型包

[两关节机械臂 SM89 模型包](evidence/interactive2-final-three/arm-sm89.zip)（80,055 B），[构建端 1000 步参考](evidence/interactive2-final-three/arm-reference.json.gz)，[独立消费端结果](evidence/interactive2-final-three/arm-consumer.json.gz)。解压 ZIP 到 `arm-sm89`，把参考 JSON 解压为 `reference.json`。安装本分支 wheel 和 NumPy 后，从源码目录外执行：

```console
python -I -m phymeo.sim._aot_smoke consume --bundle arm-sm89 --expected-sha256 fcdf1fb6ad64443100504a1569bd5e42b492a70213a908155f23912770e42f32 --reference reference.json --require-no-tyx --steps 1000 --output replay.json
```

本次可分发包的 ZIP SHA-256 为 `26c88fc357c1dcb6c2ea3c071c479e9ec5158d34a6df2d20c3c75994ce2f46e5`。消费端从包内 URDF 重建模型，只用构建时路径作来源标识。每步的关节位置、速度、驱动力和广义施力均保存为原生 FP32；其完整时序 SHA-256 为 `112b5e8f317cd8132aa9c2a0d44ea309d24b926d5ef48c3a09b39fd60467d65b`。末帧为第 1000 步、0.9765625 s，重置后的首步也逐位重现。关闭后已释放本次分配的 1400 B 设备缓冲，已加载模块数归零。另将同一试件声明为 SM80 并重建清单校验值，在 SM89 设备上按架构不匹配拒绝。这个对照验证了真实设备检查。[隔离环境](evidence/interactive2-final-three/installed-consumer.log) · [跨架构拒绝记录](evidence/interactive2-final-three/wrong-target.log)

## 回归记录

- 产品源码提交 `8e62afdfb8bd79af32897c595520df1bb86d6ed9` 构建的 wheel SHA-256 为 `fdd81304abe44beced5a941a776310d54feef0084f01effcac0c275b146bf35b`。
- 完整 `tests/sim_v1 --tyx-mode=cuda --require-tyx` 通过 753 项，零跳过，211.06 s。这个总数已含 H05 的 23 项、H08 的 22 项、H09 的 30 项，也含模型导入和旧场景 API。[逐项测试记录](evidence/interactive2-final-three/scene-suite.xml.gz)
- 在源码外通过安装的 wheel，实际验证外部流对设备状态的读取及双 URDF 与箱体的 CUDA 相互作用，两项通过。[源码外结果](evidence/interactive2-final-three/wheel-async-interaction.xml.gz)
- 共享提交逻辑的扩展回归找到了两条随引擎能力升级而过时的断言。原源码同样能复现：仿射接触自 `37897e38` 起可准入，依赖清理自 `79cafbb7` 起在失败时保留父资源。更新后的用例检查真实仿射查询不推进时间，以及撤销注入、重试关闭后父资源归零。[原版本对照](evidence/interactive2-final-three/baseline-two-transactions.xml.gz) · [更新后的两个用例](evidence/interactive2-final-three/updated-transaction-checks.xml.gz)
- 相邻 CUDA 清理专项的旧故障注入会拦截全进程数组或运行时的析构，曾在 pytest 恢复补丁时触发 Windows 访问异常。注入改为只作用于受测实例和它登记的真实释放回调；仍逐个验证释放身份、次数、重试和归零。清理与仿射受力的相邻组共 14 项通过。[初始故障](evidence/interactive2-final-three/cleanup-initial-fault.log.gz) · [修正后结果](evidence/interactive2-final-three/cleanup-regression.xml.gz)
