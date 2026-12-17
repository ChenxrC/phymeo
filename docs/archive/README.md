# 历史设计和开发记录

开发入口见[当前公共求解路径](../architecture/public-solver-path.md)和[本地回归指南](../../tests/README.md)。
以下资料用于追溯当时的约束、实现与验证。旧记录中的命令、依赖、路径和测试计数适用于各自记录的版本。

| 目录 | 内容 | 迁移前位置 |
|---|---|---|
| [plans](plans/) | 分阶段实现计划 | `docs/superpowers/plans/` |
| [specs](specs/) | 历史设计规格 | `docs/superpowers/specs/` |
| [sdd](sdd/) | 开发任务拆解、评审、验收记录 | `.superpowers/sdd/` |
| [reports](reports/) | 带日期的阶段报告、交接与旧环境 | `docs/development/` |

从原型到 P6 的验证见[早期验收记录](reports/v0-through-p6.md)。
同一份抓取承载报告只保留[正式记录](../development/p65-gripper-load-bearing.md)。
查找原始任务记录可以使用 `git show 39258056:原路径`。集成工作区的归档前版本为 `07e1af94`，其历史仅在保留分阶段提交的仓库中可用。
新增报告需注明适用提交、环境与复现方法。临时日志和运行输出留在仓库根目录的 `artifacts/` 下。
