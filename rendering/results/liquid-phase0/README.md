# 液体渲染阶段0：原生 HDR 与介质基础

本页记录阶段0的历史交付。后续原生透射、嵌套和吸收及最新支持范围见[阶段1验收](../liquid-phase1/README.md)。

本批在 codex/rendering 上完成三项基础交付：单帧曝光前 GPU 浮点输出、介质材质合同及 glTF 系数映射、介质边界几何检查。尚未开放原生水透射、完整透明深度/实例语义、薄膜、焦散或流体运动。完整实施范围及当前进度见 [16项能力CSV](../../plans/liquid-rendering-capabilities.csv) 和 [Agent实施计划](../../plans/liquid-rendering-implementation.md)。

## 交付与提交

| 单元 | 交付范围 | 提交 |
| --- | --- | --- |
| 介质材质 | DielectricMaterial 的透射、内外IOR、粗糙度、吸收颜色/米制参考距离、薄壁及介质身份；glTF transmission/ior/volume系数子集；不支持输入明确拒绝 | d55b08eb |
| 介质几何 | 封闭性、流形边/顶点、退化及重复面、绕序、独立组件朝向；精确位置拓扑归并，不自动焊接或修补 | 77246ef7 |
| 单帧 HDR | linear_output=True 和 read_linear_frame()；GPU RGBA32F曝光前输出，一次曝光/色调映射/sRGB；原RGB和传感器合同保留 | ac65b0a8 |
| 真实消费者集成 | glTF解码到几何验证、材质映射、场景准备及原生显式准入；Demo证据区分采样和实际捕获数 | 39341e60 |

本批单帧 HDR 限定独立 resident、软件阴影直光和 MSAA1，可使用方向光、面积灯、HDR环境及法线贴图。与共享位姿、光线查询反射/间接光或渐进累积的组合未在此模式开放，不能静默降级。既有渐进模式继续使用原接口。

## 验收结果

- 新增51项CPU/集成测试和4项真实GPU测试均通过；旧渐进路径6项GPU回归通过。
- 在NVIDIA GeForce RTX 4060 Laptop GPU上，HDR读回保持曝光前数值；相同场景不同曝光的原始浮点数据逐字相同，显示RGB随曝光变化。
- 显示图与原直接输出路径的RGB误差不超过1色阶；深度、实例ID和有效掩码逐字一致。
- 重复RGB每次覆盖单帧，不跨帧平均；sensor-only请求保留最后已接受RGB的独立浮点数据和帧身份。RGB发布失败后不可读取旧HDR；RGB尺寸变化、灯光变化及关闭后的资源状态均已核对。
- GPU测试的Khronos验证层错误和警告均为0；会话关闭后显式资源及分配检查归零。
- 完整DLL和shader构建通过；产物清单77项，包括8项新增linear shader，逐项检查无缺失。
- 实际g1/block.gltf的24个硬边顶点归并为8个拓扑点，12面构成封闭向外边界，体积0.001953125立方米。薄壁开放面准入与实体拒绝分别检查。
- 完整渲染包回归923项：834通过，85项因显式设备/SDK条件跳过，4项错误均为实施前已经存在的Panda recording.json固定SHA失配。本批无新增失败。首次基线的一次并发纹理缓存权限错误在针对性及整包复跑中未复现。

## Demo及复现

[本机10秒原生HDR曝光对照](C:/Users/38347/.codex/visualizations/2026/11/18/01a1ef1d-ba8a-7383-b457-0ff344befb87/liquid_research/native_hdr_demo/native_hdr_exposure_comparison_10s.mp4)

视频900×460、10.000秒、H.264、30fps、300编码帧；已目视检查及完整解码。180个编排相机时刻，每个时刻3个真实曝光会话，共540次原生capture；动画采样18fps后编码到30fps。这些采样率不表示实测实时吞吐。三个首帧的曝光前浮点SHA相同，RGB峰值为263.48687744140625。CPU只添加标签和三列排版，没有合成液体或重算光照。

在仓库根目录、设置rendering/src为PYTHONPATH并提供匹配的DLL与shader后运行：

```powershell
python -B rendering/examples/film_native_linear_hdr.py --library <匹配的phymeo_native.dll> --output <新输出目录> --device-index 1
python -B -m unittest discover -s rendering/tests/integration -p test_liquid_phase_zero.py -v
python -B -m unittest discover -s rendering/tests -p 'test_*dielectric*.py' -v
$env:PHYMEO_NATIVE_LINEAR_DLL='<匹配的phymeo_native.dll>'
python -B -m unittest discover -s rendering/tests -p test_native_linear_device.py -v
```

示例在Windows上运行，依赖NumPy、Pillow和FFmpeg，并使用Windows Arial字体。视频、构建二进制和运行缓存保留在本机交付目录，不进入源码提交。

## 后续边界

下一批从原生介质界面光学开始，仍需接入Fresnel/Snell/全反射、连续介质、实际传播长度吸收和透射阴影。当前两个后端对绑定DielectricMaterial均显式拒绝，材质声明不能作为GPU透射已经实现的证据。

几何模块不能证明任意自相交、物体间重叠或嵌套空腔正确；几何简化后还应重新验证边界。透明表面深度、背后深度、透射率和传感器身份需要在介质路径实现时另行验收。既有水与泡泡预览仍属于显示后实验合成，不能代替上述原生能力。
