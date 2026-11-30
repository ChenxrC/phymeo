# 原生水与玻璃：阶段1光滑介质验收

本批在 codex/rendering 接通了原生 GPU 的光滑实体反射、折射、全反射、严格嵌套介质与体吸收。光学在曝光前 FP32 中计算，没有使用显示后液体合成。[25项画质优先计划](../../plans/liquid-rendering-capabilities.csv)保留全部原始需求；粗糙透射等尚未实现的部分继续标为待完成。

## 功能验收样片

[10秒原生水球、玻璃球与内部空气泡](C:/Users/38347/.codex/visualizations/2026/11/18/01a1ef1d-ba8a-7383-b457-0ff344befb87/liquid_research/phase1_demo/final/native-water-glass-10s.mp4)

960×540，300次真实原生采集，H.264 30fps，10.000秒，64条光路样本/像素，32次界面事件预算。原生RGB直接交给编码器，没有CPU光学合成或降噪。相机及物体运动是作者编排，不是流体模拟。画面仍有可见蒙特卡洛噪声和几何分面。

本机RTX 4060 Laptop GPU完成采集及编码的壁钟为119.10秒，单次capture均值0.375秒；视频30fps不表示实时渲染达到30fps。300帧的fatal均为0，Vulkan验证错误/警告均为0，关闭后contexts/frames/resources均归零。影片已目视检查、完整解码及ffprobe验证。

本次计数含光栅overdraw，累计约49.67亿条路径中有18,752,306条达到事件上限，约0.378%；阴影事件截断为0。该比例不是像素错误率或能量误差，也不证明完整收敛。有限预算、样本噪声和目前的阴影近似都保留在逐帧证据中。

## 可用接口与范围

```python
from phymeo_rendering import DielectricMaterial
from phymeo_rendering.backends.native import NativeBackend

water = DielectricMaterial(
    "water", (1., 1., 1.), 0., 0.,
    ior=1.333, exterior_ior=1.,
    attenuation_color=(.34, .83, .94), attenuation_distance=1.,
)
renderer = NativeBackend(
    library_path=dll, shader_directory=shaders, device_index=1,
    resident=True, shadow_mode="ray_query", linear_output=True,
    dielectric_mode="smooth", dielectric_samples=64,
    dielectric_max_events=32, dielectric_seed=0,
    dielectric_camera_media=(),  # underwater: explicit outer-to-inner instance IDs
)
session = renderer.open_scene(scene)
try:
    capture = session.capture(frame, request)
    linear = session.read_linear_frame()  # GPU RGBA32F before exposure/display
finally:
    session.close()
```

- 默认dielectric_mode=none保持旧不透明路线；没有匹配的DLL、硬件能力或shader时明确拒绝，不降级成不透明近似。
- 本批GPU材质限solid、roughness=0、transmission=1、白base_color。吸收颜色由介质路径长度计算；薄壁、部分透射和粗糙BTDF尚未开放。
- 场景要求封闭、向外、非自交且严格嵌套或互不相交。按实例边界而非材质ID维护栈，只有透射提交出入栈，反射/TIR保持栈不变。
- 水下相机由调用方显式声明初始介质实例ID，outer到inner；不自动推断包含关系。错误栈拒绝发布并poison会话，需关闭重开；失败后不返回旧HDR。
- RGB请求在实际FP32几何上传前检查边界，并在每次捕获前检查主视锥near/far。不能把可见介质界面裁掉；seed边界的全部顶点须在far前。完整水下盒和视锥外/后方secondary几何可用。
- RGB每像素使用一个固定、依赖pixel与seed的每轴±0.025px偏移；光路样本数不是相机AA样本数。depth/ID/mask保留像素中心首个几何边界，不能当逐RGB样本精确标签或折射后目标身份。独立背后深度、透射率输出尚未增加。
- 光路末端的不透明表面复用direct+IBL，不是完整全局光照。透明阴影沿直线计算Fresnel和Beer损失，不求折射光源可见性或焦散。
- 每条路径最多2—32次界面事件，每像素1—64条光路，初始栈最多8层；预算截断显式计数。无时域累积/降噪，MSAA限1，不支持共享位姿、opaque间接光或其他反射模式混用。
- 不能在FP32中保持的系数、吸收或IOR差异，以及转换后退化的网格均显式拒绝。几何校验不证明任意自相交或空间包含关系正确。

## 验证

新增73项CPU/集成测试和10项真实GPU门槛全部通过；最终冻结版本的旧HDR4项和渐进6项GPU回归均通过。

| 设备门槛 | 独立观察或解析控制 |
| --- | --- |
| 平板透射和吸收 | IOR=1，0.25/0.75米厚度，实际线性RGB比例与color^(d/reference)比较；首个几何边界ID和深度保持 |
| Snell位移 | 平行玻璃板将预先指定像素的背景从红区移动到绿区，仍输出板的第一边界ID |
| 水/玻璃能量控制 | 同一常量环境、无吸收的水及玻璃平板 |
| 镜头外反射 | 原相机背后的真实红色目标通过介质前界面反射出现 |
| 嵌套空气腔 | 空气腔替换部分水路径后，吸收距离按解析值减少 |
| 水下相机 | 显式camera seed与独立实际段长吸收 |
| 全反射 | 相机位于IOR1.5介质内，以60度入射并命中体内指定绿色目标 |
| 彩色透射阴影 | IOR=1控制下仅光源线段跨介质，和camera路径吸收分开检查 |
| 错误初始介质 | 捕获被拒绝，不能读取上一帧HDR，关闭后资源归零 |
| 有限预算 | max_events=2时显式记录截断，不把黑色剩余贡献当成已收敛 |

完整渲染包1006项：906通过、95项因显式设备/SDK条件跳过、5个错误均为实施前已存在的问题：4个Panda recording.json固定SHA失配及1个并发纹理缓存权限错误。缓存相关6项单独重跑通过；本批新增测试无失败。

裁剪准入优化用安全AABB只作提前接受，不作拒绝依据；不确定情况仍执行真实多边形裁剪。实际三球场景的CPU准入微基准中位值约1087ms降到3.64ms，此数字不是GPU帧率。

## 复现与来源

```powershell
$env:PYTHONPATH="$PWD\rendering\src"
$env:PHYMEO_NATIVE_DIELECTRIC_DLL='<匹配的phymeo_native.dll>'
$env:PHYMEO_NATIVE_DIELECTRIC_DEVICE_INDEX='1'
python -B -m unittest discover -s rendering/tests -p test_native_dielectric_device.py -v
python -B rendering/examples/film_native_dielectric.py --library <匹配的DLL> --output <新目录> --device-index 1 --width 960 --height 540 --fps 30 --encode-fps 30 --seconds 10 --samples 64 --max-events 32
```

需匹配的Vulkan ray-query设备、验证层、DLL和全部shader；影片依赖NumPy、Pillow、FFmpeg。图像、原始HDR、逐帧计数及证据保留在本机phase1_demo/final目录，大二进制不进入源码提交。

冻结DLL SHA256：341be0a0a49e5650042808d089fa90d2362242629b539dbedf3d538752e53e41。构建清单83项，含6个新的dielectric fragment变体；影片记录全部shader哈希。

| 单元 | 提交 |
| --- | --- |
| 独立光学数值与介质栈参考 | fb8a43ab |
| 主视锥介质裁剪准入 | 313f9462 |
| 原生GPU介质光路 | 6ddd705f |
| 安全裁剪快速路径 | 2ee76a27 |
| 公共后端接口、FP32打包与准入 | df3af42f |
| 场景、设备门槛与影片示例 | f390c0e6 |

公式依据及独立测试入口见[dielectric_optics.py](../../src/phymeo_rendering/dielectric_optics.py)和[test_dielectric_optics.py](../../tests/test_dielectric_optics.py)。

## 后续

按修订计划先完成Q00画质基线、Q01相机抗锯齿和Q02曲面法线，再推进Q03—Q06累积与降噪；之后补L06粗糙透射、时域稳定、薄膜及流体表面。原样片作为待修复画质基线保留。当前功能样片不能替代粗糙BTDF、泡泡薄膜、泡沫、流体求解、通用焦散或独立渲染器全图精度验收。
