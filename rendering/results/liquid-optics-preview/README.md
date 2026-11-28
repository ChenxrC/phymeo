# 水与泡泡：10秒实验预览

本文归档75fc1157时的显示后实验状态。后续原生光滑介质能力见[阶段1验收](../liquid-phase1/README.md)；下表的当时未支持项不代表最新原生能力。

此例用于说明当前 Phymeo rendering 的液体渲染边界，并展示一个可运行的视觉方向。它**不是已接入公共材质接口的透明渲染器**。

## 当前支持与本次新增

| 项目 | 当前公开渲染链 | 本次实验示例 |
|---|---|---|
| 不透明金属/非金属PBR、粗糙度、法线贴图 | 支持 | 原生Vulkan绘制水池、摄影背景、池底、金属边框 |
| HDR环境、面积光、光线查询阴影、4×颜色MSAA | 支持 | 原生拍摄，保留真实相机与不透明深度 |
| 透明水、IOR、折射 | `Material`没有相关字段，纹理输出不透明 | 在CPU合成通道计算水面交点、Snell方向和Fresnel权重，查找原生底图 |
| 水下空气泡、全反射 | 未接入公共材质链 | 限于解析球体的一次入射/出射及全反射近似 |
| 肥皂泡薄膜干涉 | 未接入公共材质链 | 三个代表RGB波长的薄膜反射颜色近似，前/后壳面组合 |
| 流动、飞溅、泡沫 | 此渲染例没有流体求解 | 程序化高度场波纹、预设泡泡位置动画，不是动力学结果 |

公开能力核对入口为 `src/phymeo_rendering/assets.py` 的 `Material`、`TextureMap`、`TexturedMaterial`，以及原生 `renderer.h` 对 surface-map 输出不透明的约定。这里的“未接入”仅指当前公开渲染材质链，不能从本示例推断其他物理模块是否具备流体能力。

## 画面及限制

10秒、300帧、30fps、1440×810。一个浅水池中显示可透视的池底网格、波纹和水下空气泡，上方有四个缓慢漂浮的肥皂泡。相机缓慢环绕。摄影环境和网格纹理由程序生成，不使用其他渲染器生成画面。

原生RGB已经经过曝光和显示变换。此例将其解码到**显示线性光**，叠加解析反射/折射后再编码。它不是未曝光场景辐亮度下的完整能量输运，不能作物理精度基准。背景查找是屏幕空间近似，镜头外或遮挡背后的内容没有可靠重建。没有递归透明、光谱积分、色散、物理焦散、泡沫多重散射或流体碰撞。透明表面也未进入原生深度、实例ID和阴影，因此不能将这些传感通道当作合成画面的正确标签。

`--preview`另拍同机位不透明材质对照图，使用原生公开材质绘制水面和球体。该图只用于展示当前不透明合同的限制，不是相同BSDF问题的误差对比。

## 运行

依赖NumPy、Pillow、OpenCV、FFmpeg/ffprobe，以及匹配的Phymeo原生Vulkan DLL和SPIR-V。使用单个拍摄进程，避免并行GPU场景争抢内存。

```powershell
$env:PYTHONPATH="$PWD\rendering\src;$PWD\rendering\examples"
$env:OPENBLAS_NUM_THREADS="1"
python -B rendering/examples/film_liquid_optics_preview.py --output <输出目录> --library <phymeo_native.dll路径> --device 1 --preview --width 960 --height 540
python -B rendering/examples/film_liquid_optics_preview.py --output <输出目录> --library <phymeo_native.dll路径> --device 1
```

脚本会核对正常入射、40° Snell关系、60°水到空气全反射、零厚度薄膜反射为零，并在输出后完整解码视频及核对300帧和10秒。`film.json`保留原生诊断、实验方法和限制。

## 光学依据

- [PBRT：Specular Reflection and Transmission](https://www.pbr-book.org/4ed/Reflection_Models/Specular_Reflection_and_Transmission)，Snell定律、非偏振介质Fresnel及全反射。
- [PBRT：Dielectric BSDF](https://www.pbr-book.org/4ed/Reflection_Models/Dielectric_BSDF)，单界面与薄介质的区别。
- 薄膜示例对对称空气—水膜—空气层使用相位差 `4π n d cos(θ)/λ`，分别在650、530、460 nm计算近似颜色；没有复制外部着色器，也不把三个采样宣称为光谱渲染。
