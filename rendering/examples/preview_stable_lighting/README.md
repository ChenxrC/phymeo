# Panda 默认运动预览

摄影棚、HDR 方向与强度、曝光和 300 个原始姿态沿用同一段真实回放。每个像素用当前着色法线查询预滤波环境光（SH9），在同一点叠加面积灯直接光和材质的镜面响应。环境漫反射只进入最终颜色一次。每盏面积灯采样 16 个位置。不同实例与背景轮廓附近按原有四个子像素的真实可见性合成颜色。

短程环境遮蔽使用当前帧的场景加速结构。每个有效漫反射片元最多查询 10 个随刚体旋转的方向，按最近遮挡物的距离平滑减弱环境光。默认作用距离 25 mm，零半径用于无环境遮蔽对照。真实灯面的阴影来自面积灯各自的可见性。该运动档舍弃一次反弹带来的局部颜色传递。现有低分辨率调度和中间缓冲仍有开销，间接光射线与跨帧颜色混合已关闭。

Panda 白漆部件在场景准备时派生着色法线。原厂资产散列和材质匹配后，才沿平缓、连续且方向一致的共边合并法线。24° 以上折边、开口、UV 缝和非流形连接保留原法线。派生资产使用独立的场景键。传感器仍输出中心采样的深度、实例 ID 和有效性。

## 影片抗锯齿

同一条 300 帧 Panda 回放有两档。实时档适合交互。影片档在 2560×1440 重新计算可见性和光照，每四个子像素在线性 HDR 中合成一个 720p 像素，最后统一做曝光和显示变换。细小夹指、壳体内的小孔和同一零件上的斜边都能参与采样。附加的深度、实例 ID 与有效性使用原机位的中心采样。

可用下方构建步骤取得稳定渲染包，再运行同片对比。输出目录应使用新路径。

```powershell
python -B -m preview_stable_lighting.film_aa_bench panda --device-index 1 --package artifacts/rendering/panda-stable-surface/default --source-inputs artifacts/rendering/panda-surface-fix/sequence/inputs.json --output artifacts/rendering/my-panda-aa
```

## 构建与拍摄

从仓库根目录使用原 Vulkan 工具链、带 NumPy、Pillow 的 Python 和 FFmpeg。先按[软阴影与轮廓构建步骤](../preview_surface_quality/README.md)制成每灯 16 点且开启轮廓采样的父包。构建稳定档复用该包的 CMake 工具链配置、原生 DLL 和 Python 运行时，父包需保留。请按本机目录修改下列路径。

```powershell
$env:PYTHONPATH = "$PWD/rendering/src;$PWD/rendering/tests;$PWD/rendering/examples"
$parent = 'artifacts/rendering/panda-surface-fix/edge16'
$inputs = 'artifacts/rendering/panda-surface-fix/sequence/inputs.json'
python -B -m preview_stable_lighting.build --parent $parent
python -B -m preview_surface_quality.capture --source-inputs $inputs --output artifacts/rendering/my-stable-film --rounds 1 --movie
```

默认包为 `artifacts/rendering/panda-stable-surface/default`，拍摄机位和布光取自输入记录。显式传 `--package $parent` 可使用原稀疏一次反弹档。复核局部遮蔽、两种灯位的法线和真实开爪时，用同一父包构建零半径对照。以下命令的输出应选择新的目录。

```powershell
$stable = 'artifacts/rendering/panda-stable-surface/default'
$control = 'artifacts/rendering/my-unoccluded-package'
python -B -m preview_stable_lighting.build --parent $parent --output $control --ao-radius-m 0
python -B -m preview_stable_lighting.validate --package $stable --unoccluded-package $control --source-inputs $inputs --old-frames artifacts/rendering/panda-surface-fix/sequence/rigid-history/frames --output artifacts/rendering/my-stable-audit
```
