# 薄边显露区域的采样与重建

本入口只拍原 `guided_motion_study` 的14、15两态，从公开实验 capture/readback 取
实际几何、incoming、SH/Ns和重建总线性颜色。固定相机/灯/材质/曝光/seed0；参考复用
`thin3-ref` 中两份独立1024spp原图，逐字核验原69像素右指显露掩码。

诊断不改着色、不修改原实验目录，不执行物理；每个prepared独立进程。某69像素误差
较大不自动意味着过亮：报告保存 signed RGB/luminance、RMSE、两参考间差异，以及
每像素K25逐候选首拒绝原因、权重、incoming和支撑数。无样本的子组为null而非零误差。

## 原理和范围

- compact采用实际低分辨率hit的ID/depth/Ns，并二次核对同位置全率anchor；奇数尺寸
  超界anchor无效。旧sparse的最后tile会夹至末像素，单独处理，不混用两种规则。
- 支撑核验保持原同ID、深度相对0.003、Ns点积0.98和K25高斯权重。这里用CPU FP32
  重演已有源门，不把结果冒称GPU逐像素附加状态；靠近比较边界的样本明确标记。
- 当前薄板fixture没有HDR或uniform studio。`sparseFallback`返回0，无支撑会丢失
  间接光。若测得正亮偏，不能仅以这个回退解释；同ID/depth/Ns不证明二次可见性一致。
- near120实际有两层行为：guide的rayQuery tmax为0.12m，且命中贡献乘
  `1-smoothstep(0,R,t)`；超半径按miss处理。记录trace/estimator源SHA。
- near120与cp4是compact/4路径；旧vr2是全率guide/2路径。只有匹配的near/cp4对照
  才能较好隔离局部模型，不能把所有差异统称“同模型采样噪声”。有限参考也不是真值。
- 对照的旧首帧是全率16路径加guided显示；原参考长积累1024路径未滤波。
  显示误差为RGB8逆sRGB后的display-linear；实际scene-linear总颜色另存，不混称。
- 这是无暖身两capture诊断，墙钟含四通道，debug读回单列；不作30FPS或吞吐宣称。

## 检查显露区域

从仓库根目录运行，请将示例中的渲染包和参考目录替换为本机已有路径。
每项输出必须全新。三条独立进程总计6次真实capture，不新采参考：

```powershell
$py = (Get-Command python).Source
$root = $PWD.Path
$d="$root/artifacts/rendering/nov24"
$fixture="$root/rendering/examples/guided_motion_study.py"
& $py -B -m unittest discover -s rendering/examples/preview_edge_rescue -p test_coverage.py -v
& $py -B rendering/examples/preview_edge_rescue/diagnose.py --kind compact --adapter "$root/rendering/examples/preview_compact/runtime.py" --prepared "$d/near120-sealed" --fixture $fixture --reference "$d/thin3-ref" --prior "$d/thin3-near" --device-index 1 --output "$d/edge-near-01"
& $py -B rendering/examples/preview_edge_rescue/diagnose.py --kind compact --adapter "$root/rendering/examples/preview_compact/runtime.py" --prepared "$d/cp4" --fixture $fixture --reference "$d/thin3-ref" --device-index 1 --output "$d/edge-cp4-01"
& $py -B rendering/examples/preview_edge_rescue/diagnose.py --kind sparse --adapter "$root/rendering/examples/preview_sparse/runtime.py" --prepared "$d/vr2" --fixture $fixture --reference "$d/thin3-ref" --prior "$d/thin3-vr2" --device-index 1 --output "$d/edge-vr2-01"
& $py -B rendering/examples/preview_edge_rescue/compare.py "$d/edge-near-01" "$d/edge-cp4-01" "$d/edge-vr2-01" --output "$d/edge-comparison-01.json"
```

每目录保存 `summary.json`、69条完整 `pixels.json`、`evidence.npz`（实际全率几何、
低/全率guide、compact attributes及所选真实线性总色）、原图 `pose-14.png` / `pose-15.png`、
0/255 `exposed-right-finger.png`、实际输入和所有哈希。不会复制既有参考原件。

## 启用 GPU 补样

以已有的紧凑间接光包作为输入。构建前设置 `VULKAN_SDK`，指定包含 SDK 头文件、库和 glslang 的目录，输出使用新路径。
运行时应在引入渲染器模块之前执行 `runtime.activate(prepared)`，每个进程使用一个包。

```powershell
$parent = $PWD.Path
$adapters = "$parent/rendering/examples"
$author = "$adapters/preview_edge_rescue"
$py = (Get-Command python).Source
$prepared="$parent/artifacts/rendering/nov24/edge-prepared-01"
& $py -m unittest discover -s $author -p test_build_source.py -v
& $py "$author/build_source.py" --base "$parent/artifacts/rendering/nov24/cp4" --output $prepared --adapter-root $adapters --max-invocations 262144
cmake -S "$prepared/source/_native" -B "$prepared/build"
cmake --build "$prepared/build" --config Release
& $py "$author/build_source.py" --output $prepared --seal
```

把全分辨率 DLL、测试场景、参考图像目录和 Panda 资产路径替换成实际值后运行以下命令。

```powershell
& $py "$author/run_smoke.py" --prepared $prepared --examples-root "$parent/rendering/examples" --full-library <已验原全率DLL> --device-index 1 --validation --output "$parent/artifacts/rendering/nov24/edge-smoke-01"
& $py "$author/capture.py" --prepared $prepared --fixture <原guided_motion_study.py> --reference <原thin3-ref目录> --assets <原Panda资产目录> --device-index 1 --output "$parent/artifacts/rendering/nov24/edge-rescue-01"
```

## 运动回放

准备基于 12 厘米近场路径的补样包后，设置 `$new` 为该包目录。`--quick` 可用于短段检查。下列命令以同一相机和运动轨迹进行采集、编码和评分。

```powershell
$helper="$parent/rendering/examples/preview_sparse_motion/run.py"
& $py "$author/motion.py" --motion-helper $helper capture --prepared $new --baseline-library <原同构建全率DLL> --baseline-shaders <其SPV目录> --output "$parent/artifacts/rendering/nov24/edge-near-motion-01" --device-index 1 --resolution 720p --camera detail --studio-look recorded --channels rgb all --rounds 2 --poses 59 60 149 --film sparse
& $py "$author/motion.py" --motion-helper $helper encode "$parent/artifacts/rendering/nov24/edge-near-motion-01" --media-output "$parent/artifacts/rendering/nov24/edge-near-media-01"
& $py "$author/motion.py" --motion-helper $helper score "$parent/artifacts/rendering/nov24/edge-near-motion-01" --references "$parent/artifacts/rendering/nov24/ref1/summary.json" "$parent/artifacts/rendering/nov24/ref2/summary.json" --output "$parent/artifacts/rendering/nov24/edge-near-score-01.json"
```
