# 液体画质 B2：收敛与保边降噪

最新主/影有界BVH恢复与位域守卫已通过53/53真实GPU功能回归，core commit为bee71e05e68fe84a885871d3038a3f7581959f0a，冻结组合为a2ccbfa5483e1593f5019c1b6617ba860fc8032efa6d2dff4e05260248de69c7。原48/58/85/152关键帧已通过；完整新300帧/2400子采集影片已完成，三个960×540/30fps/10秒阶段样片均通过解码与帧数核验、关闭资源0，地址已填CSV。四case2304静态画质仍在采集，本版最终画质尚未验收。当前页面下面的65.29%高光std改善和99.96%折射对比等数字均属于旧dc56701e静态与选定profile的历史数据，不能代表最新组合或完整序列已验收。正式配置仍为每时刻8批独立HDR、真实OIDN全图strength0.1；Q04近成本质量失败，保持关闭。

## 版本与数据来源

B1基线源 `d81f88c3ba5b89c379b85185ec9715bcaa3268b3`、DLL+89shader组合 `08c90e4feaa3268c7f6639d90ff62d0c6011c01f38077d98e12b4c4153d16f9a` 位于 `liquid_research/quality_b2/baseline`，文件、Git源码及退役大归档的替代存储以 `baseline-manifest.json` 为准。

旧静态及首次frame48失败影片使用的候选DLL为 `dc56701ec4808f9c87cdef9d1bc99d7f8fd0e7976d5702000aecb08c47c9a482`，90个SPIR-V。原91个二进制及21份原始源码已逐hash冻结于 `quality_b2/failed-frame48-dc56701e`，详见 `failed-product-manifest.json`。这不是修复后的交付版本。以下两个摘要格式不同，不代表文件不同：

| 清单 | 算法 | 组合SHA256 |
| --- | --- | --- |
| q04-manifest.json | DLL先、SPV按basename排序；UTF8 basename空格hash逐行拼接 | ffe1486b417aa65c97dc52d0b3bf2c30a9ac0323a4f01ef0fc186e758e308ef2 |
| 正式run native_product_identity | 紧凑sort_keys JSON的library_sha256与shader_sha256 | abc8d1ff4aec8e29f54111d1f949835feeda6723151648cd211f2b0d7a32c683 |

旧候选首seed0完整raw/8批mean/raw-guides/mean-guides四个float32 buffer SHA与Q05pilot完全相同。该旧候选首个实际影片帧的三档RGB及两份guide也与对应静态数据逐位一致；这不是新精度修复组合的等价证明。

后续精度修复候选冻结在 `quality_b2/frame48-fixed-measured-fp64`：DLL SHA256为 `16176180e247f359bcdf416467aa3ecae23527b0e45c265455dbb04abf145f7c`，native_product_identity组合为 `4923cc878aef16896129de07e0537f50c2402175adb36da9ad621ada6e59520b`，含91个运行二进制与27份冻结源码，core commit为 `bf15b029a6464729deb39f99ea246fbc4c796db1`。正式采集前逐hash核验冻结二进制、冻结/活动源码，frame58失败后再次核验91个运行文件均未变化。

该修复只在直线shadow发生membership失败前，且原候选被条件FP64区间证明在外时，按同origin/direction/range重查一次；不是主反射/折射遍历替换或一般精度保证。真实23.39µm近切段候选在同fragment区间helper测试中被保留，不能写成硬件rayQuery端到端穿越该弦；既有薄层端到端测试另行区分。完整影片仍失败，不能把局部门槛通过称整体正确性通过。

最新整段阴影精度候选冻结在 `quality_b2/frame58-fixed-whole-shadow`，core commit为 `116722715afb8de84749379a158e862ffe6cb9d4`，DLL SHA256为 `2d5b4c763ee5987b024979c77d9ef9e39b3e3a95b8c1c5df71219a6a66eda9dd`，JSON组合为 `cb01a1433e9e2f02dc71c8fd1dd00a07fb10385b627ec912dd20d24b370820cf`。正式启动前核验91个产品与30份冻结/活动源码；frame85失败后再次核验91个产品均未变化。`root-integration-receipt.json` 绑定清单父HEAD与实际提交，`whole-shadow-preflight.json` 记录本次身份，实际现代SYNC环境记录于 `runner-preflights`。

该候选将特殊shadow恢复限定为原始整段origin/direction/range及初始介质栈，软件几何测试独立记账，不混成硬件ray query。生产序列的frame48/58分别实际执行1次恢复，软件hits分别0/2，均正常完成；这些局部通过没有覆盖整个序列。frame85失败的precision attempts=0不足以说明根因，仍待原生诊断；不能据此宣称shadow问题已普遍解决或推断主光路原因。

GPU前冻结 `quality_b2/acceptance-protocol-v1.json` 的场景、ROI、曝光和预算：8测量seed为0/7/19/42/59/71/83/97；8独立参考seed为113/127/139/151/163/179/191/211。测量8批、参考每seed64批，C16×F8、max_events32。原始四case静态共2304真实子采集，wall591.676秒。

## 静态验收与强度选择

高光为预声明水/玻璃ROI并集，所有数字来自曝光前线性HDR。

| 档位 | 跨8seed高光标准差 | 对raw降低 | 高光亮度参考bias | 高光ensemble亮度RMSE |
| --- | ---: | ---: | ---: | ---: |
| raw第一批 | 0.04866365 | — | +0.01249% | 0.01821165 |
| 原生8批mean | 0.01718075 | 64.69% | +0.04759% | 0.00668277 |
| OIDN全图strength0.1 | 0.01688914 | 65.29% | +0.04268% | 0.00656947 |

主要改善来自独立累积，OIDN作温和补充。全物体最终亮度bias为+0.01067%，RMSE由mean的0.00371794降为0.00366562。两块高光各自也满足累积标准差至少下降50%、亮度偏差不超过3%。

| 细节/轮廓 | 原生mean | 原full OIDN=1 | 最终strength0.1 |
| --- | ---: | ---: | ---: |
| ≥2px棋盘对比保留 | 100.0203% | 99.3729% | 99.9556% |
| 棋盘亮度RMSE | 0.00244669 | 0.00296122 | 0.00245079 |
| 棋盘梯度误差RMS | 0.00348183 | 0.00429367 | 0.00348561 |
| 不透明边最大位移 | 0.02361px | 0.26579px | 0.01996px |
| 不透明±2px带coverage RMSE | 0.00348968 | 0.02482463 | 0.00418473 |
| 透明边最大位移 | 0.01080px | 0.01150px | 0.01056px |
| 透明±2px带coverage RMSE | 0.00148324 | 0.00392045 | 0.00153229 |

原full1虽过原20项数字gate，却使细线RMSE/梯度增加21.03%/23.32%，保留为失败版本。随后不改ROI/seed/参考/曝光/采样/旧阈值，增加细节两项增幅≤1%的保护，在预定alpha0/.1/.25/.5/1中选最高满足条件的非零值0.1。最终增幅+0.1677%/+0.1087%，原20项gate仍全过；所有像素/场景用同一alpha，没有ROI补丁。

冻结B1的不透明/透明带RMSE为0.02980605/0.02108778。B1是4seed的C4×F16单批，本批8seed的C16×F8×8批，不能称严格同样本比较。斜边用独立面积参考，棱柱用独立交点/Beer64轴积分；原生高采样图是有限自参考，不是独立完整renderer。高光参考两组4seed差异RMS0.00418650，半/全批差异RMS0.00216716，不能当置信区间。

`final` 保留原2304次采集、full1和质量问题。`strength-study` 保留完整曲线/代表PNG。`final-strength-0p1` 静态是CPU派生，0新GPU，原raw/mean/AOV/reference按hash复用；32份新ROI逐像素核验全局FP32公式。四case seed0有完整三档NPZ/PNG，`actual-api-equivalence.json` 记录额外4次真实CPU OIDN推理：新API结果及fullfilter SHA与派生逐位相同。`quality-metrics-root.json` 为独立复核。消费者拒绝漏seed/派生项、改mask/hash、非统一weight或任意单像素替换。

## Q04未达项

GPU前冻结的128×96混合场景另用8+8seed/独立64批参考。成本包含全部pilot及production的ray/shadow查询、相机射线、actual paths和墙钟；uniform按query取nearest whole-batch，不是严格等成本。

| 方法 | 实际ray+shadow查询 | 相对uniform | 全场/球内/边带 pooled RMSE比 |
| --- | ---: | ---: | --- |
| uniform近成本 | 7,845,723 | — | 1 / 1 / 1 |
| adaptive（含pilot2,852,286） | 7,922,299 | +0.976% | 1.2667 / 1.2622 / 1.4955 |

亮度在3%内，误差却更大，质量门槛未通过。24个context的fatal/SyncVal/资源均0、alloc/free平衡只证明功能安全，不是优化收益；原失败位于 `q04-quality`，场景/种子/预算未调整。最终影片不用adaptive。

## 真实依赖、颜色、存储

使用本机UE5.8安装的OIDN2.3.1本地副本，C API实际20301，显式CPU；主库SHA `d1b86985f814d3d5f588a71dbb9c1171f510b7f05c7ee8374588831d6d2ace71`。没有冒称校验了官方发行压缩包。`quality_b2/deps/oidn-2.3.1-ue-local` 保存来源hash及 `OpenImageDenoise_v2.3.1.license`、`IntelOpenImageDenoise_License.txt`、`oneTBB_LICENSE.txt`。[官方发布](https://github.com/RenderKit/oidn/releases/tag/v2.3.1)、[API文档](https://www.openimagedenoise.org/documentation.html)为依据；样片还需可选NumPy/Pillow。依赖缺失显式报错，raw独立保留。

真实RT/HDR/high、inputScale1；guide与RGB同样本/累积，是首non-delta终端albedo/世界normal分量平均。无表面贡献的零不代表黑材质，coverage/outcomes另存，不除coverage、不重新normalize，不将噪声guide当cleanAux。公共strength默认1保原输出，0返回input拷贝仍执行真实filter；中间值是曝光前FP32全图混合，metadata记实际weight/fullfilter hash。

三档共用既有 `encode_linear_image`，固定曝光1.5/PBR-neutral/sRGB一次。B1首中末HDR与GPU PNG验证最大差1个8位码，约96.2%分量逐位同，见 `existing-display-conversion-proof.json`。Q05 pilot首轮24,635,413B完整包超过10MiB而安全停写，非render fatal；原失败及重试PNG/hash保留，pilot无可重构HDR，未当质量结果。正式目录768MiB上限，free<100MiB停写不自删。

首seed0显式native追踪device-local峰94,508,144B、host-visible峰64,802,392B，关闭均0、alloc40=free40。两类可能重叠，不能相加作总VRAM；不含驱动隐式分配/OIDN CPU内存。完整实际query/事件截断/影片成本会另列，不以nominal代actual。

## 影片与复现

最新完整尝试目录 `final-whole-shadow` 完成frame0..84共85个输出帧；frame85（t=2.8333333333秒）batch_index5即第6批触发fatal_flags=9。685个子采集已接受，第686次尝试拒绝；其中包含frame85此前5个接受批次，不能将它们计为第86个完成输出帧。新静态子采集为0，完成demo为0。

实际receipt保存 `native_capture_returned=false`、`failure_stage=native_capture`、`rgb_published=false`，发布范围明确为B2 consumer accepted output/evidence。Vulkan errors/warnings均0，overflow=false、failed counters_valid=false；precision.valid=0/error_flags=9，attempts/triangle_tests/hits/budget_failures/ambiguous_failures均0，失败计数不纳接受成本汇总，不据其0值推断原因。旧mean读取被拒绝。实际诊断为关闭前活动context，不能当作closed0；失败driver没有保存最终teardown telemetry，不能声称关闭计数验收完成。采集器和编码器进程均已结束，GPU交回诊断，scene/seed/轨迹/C16×F8/max_events32未改变。

全部685条接受记录及完整失败诊断保留在原目录，小范围汇总和91产品后验hash结论为 `quality_b2/frame85-failure-audit.json`。此前接受批次的precision均valid且budget/ambiguous失败0；失败draw另存，不混进这些成功统计。所有旧目录与本次失败目录完整保留，无部分影片作demo。

上一精度修复候选的完整复验目录是 `final-revalidated`，只完成frame0..57共58个输出帧；frame58（t=1.9333333333秒）batch_index1即第2批触发fatal_flags=1。累计465个子采集被接受，第466次尝试拒绝。frame48全部8批已通过，但后续失败表明300帧整体未通过。Vulkan validation errors/warnings均0，counter_overflow=false，failed counters_valid=false，candidate_checks=1/rejections=0；这两个候选计数不足以判定根因。失败RGB/guide未发布，旧mean也被禁止读取。

完整诊断与465条接受记录保留于 `final-revalidated`，小范围汇总为 `quality_b2/frame58-failure-audit.json`。失败前活动context的资源数不能称关闭后泄漏；本次失败driver没有保存最终teardown telemetry，不能声称关闭后的计数验收已完成。所有本次采集/编码器进程已经结束，GPU交回原生诊断；未启动新静态采集或改动scene/seed/轨迹/32events来避开失败。该目录不作demo。

首次启动时还存在一个独立的0帧环境失败：旧 `VK_LAYER_ENABLES` 设置产生弃用warning，strict validation guard拒绝输出。其逐字warning、旧环境与失败记录保留于 `final-revalidated-validation-setting-rejected`；当时没有保存实际native validation/fatal计数，不能补填。随后清除旧开关，使用 `VK_LAYER_VALIDATE_SYNC=1` 保持同步验证；本次frame58实际诊断已记录validation0/0，因此不能把该原生fatal归因于旧环境warning。额外恢复旧开关的诊断未运行。

旧候选影片只完成frame0..47共48个输出帧；frame48（t=1.6秒）的batch_index6，即第7批，触发fatal_flags=1。累计390个子采集被接受，第391次尝试失败；不是300帧/2400子采集的完成结果。异常为原生严格介质栈/边界检查失败，counter_overflow=false；失败draw的counters_valid=false，不能把这些计数作为已接受成本。旧mean被正确禁止读取，RGB/guide没有发布失败结果。

原目录 `final-strength-0p1` 完整保留 `capture-failures.jsonl`、`film-run-failure.json`、48行 `film-frames.jsonl` 和390行接受批次记录；三个仅头部的MP4不作demo。失败时活动context内资源仍存在，不能把关闭前诊断的资源数称为泄漏。GPU/build已移交原生修复，未改变seed、轨迹、灯光、32events或原验收阈值。修复后须在新目录从frame0完整重采300帧，按最终二进制差异决定静态是否重测，旧静态不能冒充修复版指标。

目标三档仍为raw第一批、原生8批mean、真实OIDN后全图strength0.1混合；每时间点独立8批，不跨时间点平均，Q07未实现。完整解码/ffprobe、资源、原始PNG/contact验收完成后才填交付地址。

精确独立重放入口为 `quality_b2/replay_frame48.py`，其frame参数可重用：首次失败用 `--frame 48 --batches 7`，state SHA256为 `39bd6f9dc0e2b0af297c9cc4ee5aad906a8d56229a4d6ee113b3b5ebbada78b9`；第二次用 `--frame 58 --batches 2` 配上一精度修复bundle，state SHA256为 `53c8faeb95d8228403c13e7d00db748dc8985d1a291fd29b449ad7f6f2f193aa`；最新失败用 `--frame 85 --batches 6` 配whole-shadow bundle，state SHA256为 `30bd9779efaa24b7472f5f83a056ebcfbcd66639dcdd3c6a6aaea6e5e105f8c6`。均需 `--library <对应冻结DLL> --output <新目录> --device-index 1`，保留完整300帧/30fps的10秒周期、C16×F8、max_events32、seed0及guide，只重现原生采样，不需OIDN。

下列是采集/分析接口示例，不代表失败候选已经可以完成影片。须先取得单GPU窗口并核验修复后的DLL+shader清单，再用新目录运行：

```powershell
Set-Location 'C:/Users/38347/.codex/worktrees/phymeo-rendering/phymeo'
$q='C:/Users/38347/.codex/visualizations/2026/11/18/01a1ef1d-ba8a-7383-b457-0ff344befb87/liquid_research/quality_b2'
$env:PYTHONPATH=(Resolve-Path rendering/src).Path
$env:PYTHONDONTWRITEBYTECODE='1'
$env:VK_LAYER_PATH=(Resolve-Path artifacts/rendering/g3-table/toolchain/Validation_Layers_Windows_64).Path
Remove-Item -LiteralPath 'Env:VK_LAYER_ENABLES' -ErrorAction SilentlyContinue
$env:VK_LAYER_VALIDATE_SYNC='1'
python rendering/examples/capture_dielectric_b2.py --mode static --library "$q/build/phymeo_native.dll" --oidn-library "$q/deps/oidn-2.3.1-ue-local/OpenImageDenoise.dll" --protocol "$q/acceptance-protocol-v1.json" --output "$q/reproduce-full" --storage-budget-mib 768 --denoise-strength 1 --device-index 1
python rendering/examples/derive_dielectric_denoise_profile.py --source "$q/reproduce-full" --output "$q/reproduce-strength-0p1" --oidn-library "$q/deps/oidn-2.3.1-ue-local/OpenImageDenoise.dll" --strength .1
python rendering/examples/analyze_dielectric_b2.py --captures "$q/reproduce-strength-0p1" --baseline "$q/baseline"
python rendering/examples/capture_dielectric_b2.py --mode film --library "$q/build/phymeo_native.dll" --oidn-library "$q/deps/oidn-2.3.1-ue-local/OpenImageDenoise.dll" --protocol "$q/acceptance-protocol-v1.json" --output "$q/reproduce-strength-0p1" --storage-budget-mib 768 --denoise-strength .1 --device-index 1
python rendering/examples/make_dielectric_b2_contact.py --captures "$q/reproduce-strength-0p1"
```

contact选0/75/150/225/299帧，三档同尺度；固定ROI只4倍最近邻及标注。H264解码contact与0/150/299无损PNG分别标明。固定屏幕ROI显示码差含真实运动、混叠、MC和编码，没有严格运动配准，不是纯时间噪声或Q07验收。depth/ID/mask仍为像素中心首几何界面，不是折射后目标身份。

仍限光滑封闭实体、均质吸收和作者刚体动画；没有新增流体求解、粗糙BTDF、薄膜干涉、折射焦散、完整GI或纹理足迹过滤。静态保细节达标不等于整体写实或时间稳定性完成。
