# 双 Panda 自主换抓旋入两圈

左臂持板，右爪在已经啮合的螺头上起步。冻结策略在摩尔线程 S4000 上把螺杆转了 **2.00224 圈**，轴向推进 **3.138 mm**。逐拍确认了三次双指松开、腕部反向回程、重新夹持并超过先前最深位置的动作。影片按实测时间回放。4.4 至 5.8 秒的一次换抓同时显示两侧法向力归零、腕部回转约 150° 和接触恢复。[18 秒回放](../../artifacts/s4000-panda-multiturn-20261128/multiturn.mp4) · [冻结参数](../../examples/checkpoints/panda-multiturn/policy.json) · [设备记录](../../artifacts/s4000-panda-multiturn-20261128/device02.json) · [换抓事件](../../artifacts/s4000-panda-multiturn-20261128/regrasp02.json)

## 哪些动作是学到的

每 40 ms，策略读取右腕角度和速度、两指的位置和速度、两垫法向力、螺杆相对板的角度和转速、目标剩余角度，以及上次两路命令。28 个通过交互回报选出的系数共同决定腕部驱动方向与大小、双指目标开度。腕部输出映射为相对实测腕角最多 0.16 rad 的位置目标偏移，两指各自有力限和位置伺服。13 个其他臂关节维持实录装配姿态。输入中没有步数、动作阶段或换抓时刻。

训练在 S4000 主机的 CPU 原生 MuJoCo 上做闭环策略搜索。第一批 24 代、每代 24 个候选、一个起点。第二批从第一批实测赢家开始，用三个训练腕角做 20 代、每代 24 个候选，奖励增加了接近终角后的稳态、导程偏差和命令变化成本。两批共 2,016 条 18 秒物理轨迹。此处采用交叉熵法直接优化策略参数。压缩保存检查点、逐代摘要及少数验证轨迹。[训练器](../../examples/panda_multiturn_train.py) · [策略与特征](../../examples/_panda_multiturn_policy.py)

螺杆的转轴和轴向滑动均为被动自由度。螺距为 1.5 mm/圈，导程误差产生功共轭的反力和力矩，转轴有 0.025 N·m 干摩擦。两指通过接触推动螺头。物理步长 2 ms，S4000 回放共 9,001 步、450 次策略决策、90,010 次设备内核完成。主机承担策略推理、运动学观测和控制力准备。任务范围为已啮合旋入，取散件、找孔起牙和终拧扭矩属于后续阶段。[场景与被动接触模型](../../examples/_panda_multiturn_scene.py) · [设备回放入口](../../examples/panda_multiturn_musa.py)

## 独立验证

资格按实际板与工件的相对姿态、双垫传力和每物理拍的轴向进给计算。目标是 2 圈、3 mm，终点允许偏差分别为 0.025 圈和 0.15 mm。在末 0.1 秒内还要满足运动稳定门槛。全程轴向位移与名义导程的偏差须在 0.15 mm 以内。独立初态来自单独采集的 CPU03 源记录；训练仅使用 MUSA02 起始记录。

| 第二批冻结权重 | 实测终圈 | 轴向进给 | 全程最大导程偏差 | 停稳 | 两圈均有双垫作功 |
|---|---:|---:|---:|---|---|
| 原生 CPU，独立起腕偏置 −0.20 rad | 2.00054 | 3.136 mm | 0.173 mm | 通过 | 通过 |
| 原生 CPU，独立起腕偏置 +0.20 rad | 2.00337 | 3.139 mm | 0.165 mm | 通过 | 通过 |
| MUSA，独立装配源原腕角 | 2.00224 | 3.138 mm | 0.184 mm | 通过 | 通过 |

保持相同的 14 路手臂目标、单独把双指目标改为全开，两组 CPU 对照都只转了 0.07545 圈。S4000 每圈首次取得的净进度中，分别有 95.2% 和 96.1% 能与同拍真实双垫载荷和正向合扭矩对应。三次已确认换抓之外，另外七段接触变化未满足完整判据。两组 CPU 留出还在 1.6–2.0 秒间加入最高 0.12 N·m 的耗散制动。正偏置轨迹出现一次窗口内实测打滑后恢复；负偏置轨迹未产生满足这个判据的窗口事件。这两次回放不足以估计一般的恢复成功率。[独立留出与开夹对照](../../artifacts/s4000-panda-multiturn-20261128/eval02.json) · [计分源码](../../examples/_panda_multiturn_metrics.py)

**严格路径精度仍未通过。** S4000 首次越限在 8 ms，最大偏差发生在 11.196 s。第三批把每个 2 ms 物理输入的峰值误差加入训练，在相同质量、摩擦、螺距与验收门槛下，又搜索了 1,008 条轨迹。新留出腕角 ±0.23 rad 下，两条都转到两圈并停稳，最大偏差仍为 0.165 mm 左右。保留有 S4000 完整验证的第二批权重作为本次交付。下一步应验证初始轴向载荷瞬态，再让策略观测轴向误差并控制沿板轴的小幅让位，使用同一开夹、扰动和导程验证。更广的复位分布和整段拾取、起牙、终拧任务另行评测。[第三批独立结果](../../artifacts/s4000-panda-multiturn-20261128/eval03.json)

## 重放

在安装了项目及对应后端的环境中，从仓库根目录运行。以下路径使用归档的独立 CPU03 输入。S4000 回放会检查设备名称、输入状态与力的时相、实发控制及内核完成数。

```bash
DATA=artifacts/s4000-panda-grasp-insert-20261126
python examples/panda_multiturn_musa.py \
  --scene "$DATA/cpu03-scene.xml" --trace "$DATA/cpu03-closed.npz" \
  --summary "$DATA/cpu03-summary.json" --eval-source \
  --policy examples/checkpoints/panda-multiturn/policy.json \
  --cache /tmp/phymeo-musa-cache --steps 9001 --out multiturn-replay

python examples/panda_multiturn_film.py \
  --scene "$DATA/cpu03-scene.xml" --trace "$DATA/cpu03-closed.npz" \
  --summary "$DATA/cpu03-summary.json" --eval-source \
  --rollout multiturn-replay/trace.npz --receipt multiturn-replay/report.json \
  --backend-label "MTT S4000" --out multiturn-replay.mp4
```

这次影片在本机用 OpenGL 读取 S4000 保存的逐拍状态。云容器系统的 EGL 加载器文件为空。画面上黄色标记随螺头刚性转动，右侧俯视和下方曲线都取自同一条轨迹。
