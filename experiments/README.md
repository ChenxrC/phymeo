# 实验入口

常规建模与求解使用 [PHYMEO 公共入口](../README.md)。研究实验有各自的依赖、输入与验收范围。

| 位置 | 用途 | 维护边界 |
|---|---|---|
| [area_pressure](area_pressure/) | 面压力、摩擦与操作任务，含参考生成和查看器 | 仓库内实验，保留现有模块路径和场景输入 |
| [contact_selection](contact_selection/) | 接触选择策略和独立参考 | 仓库内实验，保留对照测试 |
| [phymeo.experiments](../src/phymeo/experiments/) | 现有脚本、示例与研究回归复用的场景 | 随 wheel 提供，保持 Python 导入兼容 |

先用 `python tools/test.py full --group experiment --collect-only` 查看研究回归。
部分实验也由接触与设备专项调用。独立外部对照所需的原生引擎由对应实验环境提供。
请将生成的图像、训练检查点和性能日志写入 `artifacts/`。供回归复用的原始数据应记录来源和重建方法。
