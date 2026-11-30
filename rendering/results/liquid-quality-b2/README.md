# B2 高光降噪最终结果

本场景完整验收通过：20项原门槛与2项细节保护均通过；新采集4,704批、65个关闭资源归零的会话。三个实物视频均完整CPU解码为300帧、10秒。

采用8批独立场景线性HDR均值；真实OIDN RT完整滤波后，以全图统一strength=0.1在曝光前混合。raw保留，所有像素使用同一权重，cleanAux=False；没有按ROI局部修图或跨时间累积。

## 新实物测量

| 冻结ROI | raw std | 8批mean std | strength0.1 std | mean噪声下降 | 最终噪声下降 | mean亮度偏差 | 最终亮度偏差 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 水球高光 | 0.02763887 | 0.009964542 | 0.009926078 | 63.9474% | 64.0865% | +0.1021% | +0.1022% |
| 玻璃高光 | 0.06174115 | 0.02171348 | 0.02129064 | 64.8314% | 65.5163% | +0.0162% | +0.0085% |
| 高光合并 | 0.04866365 | 0.01718075 | 0.0168892 | 64.6949% | 65.2940% | +0.0476% | +0.0427% |
| 整物体内部 | 0.02809942 | 0.009941109 | 0.009765095 | 64.6217% | 65.2481% | +0.0141% | +0.0107% |

std为8个测量种子的逐像素亮度方差均方根；亮度偏差相对另外8个种子、每种子64批的有限native参考。

| ROI亮度RMSE | raw | 8批mean | strength0.1 |
|---|---:|---:|---:|
| 高光合并 | 0.01821168 | 0.006682768 | 0.006569488 |
| 整物体内部 | 0.01016097 | 0.003717973 | 0.003665657 |

上表RMSE比较的是8种子均值图与有限参考，不是单种子pooled RMSE。高光参考4+4种子差异RMS=0.004186517，32/64批参考差异RMS=0.002167152；这两项不是置信区间。

| 轮廓 | mean最大位移(px) | 最终最大位移(px) | B1 band RMSE | mean band RMSE | 最终 band RMSE |
|---|---:|---:|---:|---:|---:|---:|
| 不透明斜边 | 0.02360882 | 0.01995712 | 0.02980605 | 0.003489682 | 0.004184733 |
| 透明斜边 | 0.01079885 | 0.01055861 | 0.02108778 | 0.001483238 | 0.001532291 |

| 折射棋盘细节 | raw | 8批mean | strength0.1 |
|---|---:|---:|---:|
| 对比保留率 | 100.06128% | 100.02032% | 99.95557% |
| 亮度RMSE | 0.006595754 | 0.00244669 | 0.002450794 |
| gradient误差RMS | 0.009287341 | 0.003481827 | 0.003485611 |

最终相对mean的细节RMSE变化+0.1677%，gradient误差变化+0.1087%，均满足新增1%保护。

## 视频与证据

| 实物 | 完整解码 | SHA-256 |
|---|---|---|
| [单批raw](<C:/Users/38347/.codex/visualizations/2026/11/18/01a1ef1d-ba8a-7383-b457-0ff344befb87/liquid_research/quality_b2/final-bvh-precision/b2-raw-10s.mp4>) | 300帧 / 10s | `f44de0d79df948ac095087d23975db376eb8cd0ca6f0e0db8aaed5488d52b893` |
| [8批均值](<C:/Users/38347/.codex/visualizations/2026/11/18/01a1ef1d-ba8a-7383-b457-0ff344befb87/liquid_research/quality_b2/final-bvh-precision/b2-mean-10s.mp4>) | 300帧 / 10s | `ac3afddf61adf256bd0dbd59fe8642b9547c9487acf7f2b385632158088b8e4e` |
| [全图strength0.1](<C:/Users/38347/.codex/visualizations/2026/11/18/01a1ef1d-ba8a-7383-b457-0ff344befb87/liquid_research/quality_b2/final-bvh-precision/b2-denoised-10s.mp4>) | 300帧 / 10s | `d225f86fc343700d86ccb5076ee8b6b766e61ada92ea6497e66544dc77c462d7` |

动态采集2,400批，静态采集2,304批；4个静态场景×(8个测量种子×8批+8个参考种子×64批)，共64静态会话+1影片会话。film/static实测墙钟分别2008.21s / 3037.76s。

代码验证：GPU 53项；native 379项（271执行通过/108条件跳过）；消费者22项；真实OIDN DLL验收套件9项（直接API子项7）。最终实物validation错误/警告均0，所有会话关闭资源归零，失败draw不进入成本或成功统计。

核心commit：`bee71e05e68fe84a885871d3038a3f7581959f0a`。冻结35源码/91运行文件逐hash复核，DLL SHA-256=`e45450dfb39a534dfca5fe51f1ec80ea980b21b767051429fade7fbcc3d4db61`，产品组合=`a2ccbfa5483e1593f5019c1b6617ba860fc8032efa6d2dff4e05260248de69c7`。

完整数字与来源：[质量指标](<C:/Users/38347/.codex/visualizations/2026/11/18/01a1ef1d-ba8a-7383-b457-0ff344befb87/liquid_research/quality_b2/final-bvh-precision/quality-metrics.json>), [逐批/视频/资源审计](<C:/Users/38347/.codex/visualizations/2026/11/18/01a1ef1d-ba8a-7383-b457-0ff344befb87/liquid_research/quality_b2/final-bvh-precision/root-final-audit.json>), [独立HDR数学复核](<C:/Users/38347/.codex/visualizations/2026/11/18/01a1ef1d-ba8a-7383-b457-0ff344befb87/liquid_research/quality_b2/final-bvh-precision/root-independent-hdr-math.json>), [53项GPU与CPU验证](<C:/Users/38347/.codex/visualizations/2026/11/18/01a1ef1d-ba8a-7383-b457-0ff344befb87/liquid_research/quality_b2/final-validation-summary.json>), [原始源码/二进制清单](<C:/Users/38347/.codex/visualizations/2026/11/18/01a1ef1d-ba8a-7383-b457-0ff344befb87/liquid_research/quality_b2/main-v4-bitfield-profile/manifest.json>), [Git核心绑定](<C:/Users/38347/.codex/visualizations/2026/11/18/01a1ef1d-ba8a-7383-b457-0ff344befb87/liquid_research/quality_b2/main-v4-bitfield-profile/root-integration-receipt.json>)。

## 范围与已保留历史

- ROI、门槛与8测量/8参考种子在采集前冻结；参考为64批native自参考，具有有限采样误差，未冒充独立完整渲染器。轮廓另用解析参考；B1与B2样本预算不同，band对照不等同同成本实验。
- Q04同近似query成本质量实验失败，保持关闭；Q07时域降噪未实现。本片为 authored 刚体动画与光学渲染，不是流体求解器。
- 精度恢复依赖明确的binary64算术假设及实测设备/驱动/编译器/产品profile；不是对所有Vulkan设备和所有输入的证明。严格栈、IOR、未决区间和预算失败仍拒绝发布。
- 历史48：阴影假阳性；58：真实近切段硬件距离反序；85：primary入口/出口硬件t量化为同值；152：旧4-call预算不足。v3全扫描候选曾device-lost，但缺原始只读二进制实物，不能宣称其根因已严格证明。range guard曾实测原始bits保留而分类误判，最终改为指数/尾数位域并通过负例；不据此推断普遍驱动根因。
- 旧dc567静态“65.29%”属于历史产品/采样结果，旧片失败未完成；本报告上面的新数字均取自本次final-bvh-precision，未沿用旧数。

历史细节：[开发计划与已知边界](<C:/Users/38347/.codex/worktrees/phymeo-rendering/phymeo/rendering/plans/liquid-b2-highlight-denoising.md>), [原frame48证据](<C:/Users/38347/.codex/visualizations/2026/11/18/01a1ef1d-ba8a-7383-b457-0ff344befb87/liquid_research/quality_b2/frame48-debug>), [原frame58证据](<C:/Users/38347/.codex/visualizations/2026/11/18/01a1ef1d-ba8a-7383-b457-0ff344befb87/liquid_research/quality_b2/frame58-debug>), [原frame85证据](<C:/Users/38347/.codex/visualizations/2026/11/18/01a1ef1d-ba8a-7383-b457-0ff344befb87/liquid_research/quality_b2/frame85-debug>), [精度恢复说明及v3证据缺口](<C:/Users/38347/.codex/visualizations/2026/11/18/01a1ef1d-ba8a-7383-b457-0ff344befb87/liquid_research/quality_b2/main-precision-technical-notes.json>)。

## 复现入口

协议：[acceptance-protocol-v1.json](<C:/Users/38347/.codex/visualizations/2026/11/18/01a1ef1d-ba8a-7383-b457-0ff344befb87/liquid_research/quality_b2/acceptance-protocol-v1.json>)，SHA-256=`ee4ce381fd75ae99f16aa47ac6e75329ced248a24e1a47a1ad9f92be823def9b`。采集配置：[film](<C:/Users/38347/.codex/visualizations/2026/11/18/01a1ef1d-ba8a-7383-b457-0ff344befb87/liquid_research/quality_b2/final-bvh-precision/film-run-configuration.json>) / [static](<C:/Users/38347/.codex/visualizations/2026/11/18/01a1ef1d-ba8a-7383-b457-0ff344befb87/liquid_research/quality_b2/final-bvh-precision/static-run-configuration.json>)。

采集须由GPU所有者按 [revalidation-commands.ps1](<C:/Users/38347/.codex/visualizations/2026/11/18/01a1ef1d-ba8a-7383-b457-0ff344befb87/liquid_research/quality_b2/revalidation-commands.ps1>) 在另一全新目录执行；不要覆盖已验收实物。采集入口为 [capture_dielectric_b2.py](<C:/Users/38347/.codex/worktrees/phymeo-rendering/phymeo/rendering/examples/capture_dielectric_b2.py>)，分析入口为 [analyze_dielectric_b2.py](<C:/Users/38347/.codex/worktrees/phymeo-rendering/phymeo/rendering/examples/analyze_dielectric_b2.py>)。

本次独立审计与README生成命令（这些命令不启动GPU）：

```powershell
python -B 'C:\Users\38347\.codex\visualizations\2026\11\18\01a1ef1d-ba8a-7383-b457-0ff344befb87\liquid_research\quality_b2\audit_final_b2.py' --captures 'C:\Users\38347\.codex\visualizations\2026\11\18\01a1ef1d-ba8a-7383-b457-0ff344befb87\liquid_research\quality_b2\final-bvh-precision' --manifest 'C:\Users\38347\.codex\visualizations\2026\11\18\01a1ef1d-ba8a-7383-b457-0ff344befb87\liquid_research\quality_b2\main-v4-bitfield-profile\manifest.json' --expected-bundle 'a2ccbfa5483e1593f5019c1b6617ba860fc8032efa6d2dff4e05260248de69c7'
python -B 'C:\Users\38347\.codex\visualizations\2026\11\18\01a1ef1d-ba8a-7383-b457-0ff344befb87\liquid_research\quality_b2\crosscheck_fresh_hdr.py' --captures 'C:\Users\38347\.codex\visualizations\2026\11\18\01a1ef1d-ba8a-7383-b457-0ff344befb87\liquid_research\quality_b2\final-bvh-precision'
python -B 'C:\Users\38347\.codex\visualizations\2026\11\18\01a1ef1d-ba8a-7383-b457-0ff344befb87\liquid_research\quality_b2\prepare_final_readme.py' --captures 'C:\Users\38347\.codex\visualizations\2026\11\18\01a1ef1d-ba8a-7383-b457-0ff344befb87\liquid_research\quality_b2\final-bvh-precision'
```

生成器在完成标记、20+2质量门槛、三份passed审计、源码/产品hash和三个视频完整解码全部通过后才写入本报告。
