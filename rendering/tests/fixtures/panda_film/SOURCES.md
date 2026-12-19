# 十秒连续 Panda 抓取与空手回程

物理求解器从原来的偏心抓取初态出发，以 0.625 ms 推进 16,000 个连续步。沿用原八个时间点和控制目标，在 2.25–10.00 秒增加一次平滑的开爪回程。整段中方块都是自由刚体。源码外的播放器只需本目录的记录和[原机器人模型](../panda_replay/panda.urdf)。

[trace.json](trace.json) 保存 30 Hz 下的 300 个独立原始出步记录，含真实关节、指垫载荷、方块朝向与速度。采样取距时间窗口右端最近的出步，等距取较早者。原归档摘要为 `c58e3447cd6d95c52715c07f038318203eaa3892f486317226c8b93350cad0f9`。[manifest.json](manifest.json) 绑定模型、原归档、选中的记录及各自字节。[recording.json](recording.json) 记录搬运和放置结果。

在安装了本项目的环境，用 `python rendering/examples/record_panda_film.py --output <新的目录>` 重新生成完整物理归档及本摘录。轨迹只在录制时推进，拍摄使用只读输入。
