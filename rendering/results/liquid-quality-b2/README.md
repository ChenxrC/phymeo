# 液体画质 B2：收敛与保边降噪

四场景静态验收在下述候选版本上完成。选定profile为每时间点8批独立原生采样，加真实OIDN结果与mean的全图0.1强度FP32混合。高光噪声标准差下降65.29%，2px折射纹理对比保留99.96%，细节RMSE/梯度增幅均在新增1%保护内。300帧影片在frame48第7批触发原生介质栈失败，尚无完成demo；静态结果不代表长序列正确性已经通过。Q04自适应的近成本质量实验也未达标，保持默认关闭。

## 版本与数据来源

B1基线源 `d81f88c3ba5b89c379b85185ec9715bcaa3268b3`、DLL+89shader组合 `08c90e4feaa3268c7f6639d90ff62d0c6011c01f38077d98e12b4c4153d16f9a` 位于 `liquid_research/quality_b2/baseline`，文件、Git源码及退役大归档的替代存储以 `baseline-manifest.json` 为准。

本页静态与失败影片使用的候选DLL为 `dc56701ec4808f9c87cdef9d1bc99d7f8fd0e7976d5702000aecb08c47c9a482`，90个SPIR-V。原91个二进制及21份原始源码已逐hash冻结于 `quality_b2/failed-frame48-dc56701e`，详见 `failed-product-manifest.json`。这不是修复后的交付版本。以下两个摘要格式不同，不代表文件不同：

| 清单 | 算法 | 组合SHA256 |
| --- | --- | --- |
| q04-manifest.json | DLL先、SPV按basename排序；UTF8 basename空格hash逐行拼接 | ffe1486b417aa65c97dc52d0b3bf2c30a9ac0323a4f01ef0fc186e758e308ef2 |
| 正式run native_product_identity | 紧凑sort_keys JSON的library_sha256与shader_sha256 | abc8d1ff4aec8e29f54111d1f949835feeda6723151648cd211f2b0d7a32c683 |

首seed0完整raw/8批mean/raw-guides/mean-guides四个float32 buffer SHA与Q05pilot完全相同。首个实际影片帧的三档RGB及两份guide也与对应静态数据逐位一致。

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

当前影片尝试仅完成frame0..47共48个输出帧；frame48（t=1.6秒）的batch_index6，即第7批，触发fatal_flags=1。累计390个子采集被接受，第391次尝试失败；不是300帧/2400子采集的完成结果。异常为原生严格介质栈/边界检查失败，counter_overflow=false；失败draw的counters_valid=false，不能把这些计数作为已接受成本。旧mean被正确禁止读取，RGB/guide没有发布失败结果。

原目录 `final-strength-0p1` 完整保留 `capture-failures.jsonl`、`film-run-failure.json`、48行 `film-frames.jsonl` 和390行接受批次记录；三个仅头部的MP4不作demo。失败时活动context内资源仍存在，不能把关闭前诊断的资源数称为泄漏。GPU/build已移交原生修复，未改变seed、轨迹、灯光、32events或原验收阈值。修复后须在新目录从frame0完整重采300帧，按最终二进制差异决定静态是否重测，旧静态不能冒充修复版指标。

目标三档仍为raw第一批、原生8批mean、真实OIDN后全图strength0.1混合；每时间点独立8批，不跨时间点平均，Q07未实现。完整解码/ffprobe、资源、原始PNG/contact验收完成后才填交付地址。

精确独立重放入口为 `quality_b2/replay_frame48.py`：`--frame 48 --batches 7 --library <冻结DLL> --output <新目录> --device-index 1`。它保留300帧/30fps的完整10秒周期、C16×F8、max_events32、seed0及guide。预期frame/camera state SHA256为 `39bd6f9dc0e2b0af297c9cc4ee5aad906a8d56229a4d6ee113b3b5ebbada78b9`，只重现原生采样，不需OIDN。

下列是采集/分析接口示例，不代表失败候选已经可以完成影片。须先取得单GPU窗口并核验修复后的DLL+shader清单，再用新目录运行：

```powershell
Set-Location 'C:/Users/38347/.codex/worktrees/phymeo-rendering/phymeo'
$q='C:/Users/38347/.codex/visualizations/2026/11/18/01a1ef1d-ba8a-7383-b457-0ff344befb87/liquid_research/quality_b2'
$env:PYTHONPATH=(Resolve-Path rendering/src).Path
$env:PYTHONDONTWRITEBYTECODE='1'
$env:VK_LAYER_PATH=(Resolve-Path artifacts/rendering/g3-table/toolchain/Validation_Layers_Windows_64).Path
python rendering/examples/capture_dielectric_b2.py --mode static --library "$q/build/phymeo_native.dll" --oidn-library "$q/deps/oidn-2.3.1-ue-local/OpenImageDenoise.dll" --protocol "$q/acceptance-protocol-v1.json" --output "$q/reproduce-full" --storage-budget-mib 768 --denoise-strength 1 --device-index 1
python rendering/examples/derive_dielectric_denoise_profile.py --source "$q/reproduce-full" --output "$q/reproduce-strength-0p1" --oidn-library "$q/deps/oidn-2.3.1-ue-local/OpenImageDenoise.dll" --strength .1
python rendering/examples/analyze_dielectric_b2.py --captures "$q/reproduce-strength-0p1" --baseline "$q/baseline"
python rendering/examples/capture_dielectric_b2.py --mode film --library "$q/build/phymeo_native.dll" --oidn-library "$q/deps/oidn-2.3.1-ue-local/OpenImageDenoise.dll" --protocol "$q/acceptance-protocol-v1.json" --output "$q/reproduce-strength-0p1" --storage-budget-mib 768 --denoise-strength .1 --device-index 1
python rendering/examples/make_dielectric_b2_contact.py --captures "$q/reproduce-strength-0p1"
```

contact选0/75/150/225/299帧，三档同尺度；固定ROI只4倍最近邻及标注。H264解码contact与0/150/299无损PNG分别标明。固定屏幕ROI显示码差含真实运动、混叠、MC和编码，没有严格运动配准，不是纯时间噪声或Q07验收。depth/ID/mask仍为像素中心首几何界面，不是折射后目标身份。

仍限光滑封闭实体、均质吸收和作者刚体动画；没有新增流体求解、粗糙BTDF、薄膜干涉、折射焦散、完整GI或纹理足迹过滤。静态保细节达标不等于整体写实或时间稳定性完成。
