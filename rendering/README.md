# Phymeo 独立渲染引擎

[原生水与玻璃光学基础](results/liquid-phase1/README.md)提供10秒功能验收样片、显式smooth介质接口、嵌套与吸收门槛，以及噪声、预算和传感器语义限制。

[画质B1](results/liquid-quality-b1/README.md)记录像素采样与安全法线；[画质B2](results/liquid-quality-b2/README.md)记录独立HDR累积、终点辅助通道、保细节OIDN、主光路与阴影精度恢复。B2在冻结场景通过53项GPU门槛及完整300帧/四场景画质验收；自适应采样质量尚未通过，保持关闭。

[渲染快速入门（中文）](docs/quickstart-zh.md)提供启动命令、后台仿真接入、相机查看和模型下载后的行走示例。

[打开引擎架构图](architecture.html) · [画质目标与 R0–R4 路线图](../docs/rendering/roadmap.html)

[开发计划与 agent 分工](plans/README.md)列出七个模块的任务单、合并次序及整机验收方法。接手单个模块从分工表进入，负责集成或签收可直接阅读[上下游合并计划](plans/08-integration.md)和[最终验收规程](plans/09-acceptance.md)。

[独立安装包与验收结果](results/g5/README.md)提供 Windows 上实测的 wheel，以及从安装包生成的三种后端标定桌画面。

这个目录是一个独立 Python 项目，发行名为 `phymeo-rendering`，导入名为 `phymeo_rendering`。基础包仅依赖 Python 3.11+ 标准库，可读取程序场景、规划一次曝光，并校验后端返回的帧包。G3 已接通三条真实离屏路径。可并排查看[标定桌原图、测量结果与复现步骤](results/g3/README.md)。

## 运镜时稳定木纹与清漆高光

`install_specular_antialiasing` 在 Cycles 着色时估算像素覆盖的法线变化，并相应调整平均法线和 GGX 粗糙度。对已经采集的序列，`denoise_specular` 单独跟踪相邻帧的镜面反射，拒绝遮挡、切镜和不可信的运动历史。前者接入 Blender 材质图，后者是独立的 Python 后处理器。Phymeo 原生 Vulkan 的 `StudioRenderer` 拍摄会话目前没有导出这套独立的镜面、位置及材质引导通道；下列示例使用 Blender 4.5 的 Cycles 生成输入。

**第一步，在 Blender 里采集单个连续镜头。** 示例处理不透明刚体和单目相机。将下段保存为 `capture.py`，从仓库根目录执行 `blender -b table.blend --python-exit-code 1 --python capture.py -- rendering/src Wood captures`。用场景中实际的材质名替换 `Wood`。该材质须用 Principled BSDF，法线连接切线空间 Normal Map，贴图为 Non-Color，使用 Object 坐标的平面或盒式投影。自定义 UV 映射可通过 `coordinate_differentials` 传入两个纹理坐标微分插槽。采集会在内存中替换合成器、为网格分配独立 ID，并添加粗糙度通道，运行脚本时使用场景副本。

```python
# capture.py • Blender Python
import json
import sys
from pathlib import Path

import bpy

src, material_name, target = sys.argv[sys.argv.index("--") + 1:]
sys.path.insert(0, str(Path(src).resolve()))
from phymeo_rendering.adapters.cycles_specular import install_specular_antialiasing
from phymeo_rendering.adapters.cycles_passes import camera_pose, configure_specular_capture

out = Path(target).resolve()
out.mkdir(parents=True, exist_ok=True)
scene = bpy.context.scene
scene.render.engine = "CYCLES"
scene.render.use_compositing = True
handle = install_specular_antialiasing(bpy.data.materials[material_name], scene=scene)
objects = configure_specular_capture(scene, out, replace_compositor=True, reindex_objects=True)
for index in range(scene.frame_start, scene.frame_end + 1):
    scene.frame_set(index)
    bpy.context.view_layer.update()
    handle.update_camera(scene)
    pose = camera_pose(scene, objects)
    bpy.ops.render.render()
    (out / f"pose-{index:04d}.json").write_text(json.dumps(pose), encoding="utf-8")
```

**第二步，在普通 Python 中处理整个镜头。** 从仓库根目录执行以下命令。第一条安装主机所需的 OpenEXR、NumPy 和 OpenCV。第二条读取同一镜头的 EXR 与相机姿态，按帧号匹配相邻原图，在 `filtered` 目录逐帧写出 32 位场景线性 RGB。需要统一显示变换后再编码。

```shell
python -m pip install "./rendering[temporal,cycles-exr]"
python -m phymeo_rendering.adapters.cycles_sequence captures filtered
```

检查单帧可在第二条命令末尾加 `--frame 197`。用 `--strength 0` 可输出相同采集结果中关闭时域层的对照。每个连续镜头使用一个独立的采集目录；时域处理仅使用紧邻帧，遇到序号缺口会断开历史。直接集成到其他渲染器时，将线性总光照、独立镜面分量和引导通道构造成 `SpecularFrame`，再用 `denoise_specular` 合成。

采集器分别降噪独立的镜面和其余光照通道，后处理只把合成图中的镜面贡献替换为时间滤波结果。屏幕运动以像素为单位，由当前帧指向邻帧，横轴向右、纵轴向下。几何运动用于剔除遮挡；反射运动可由调用方传入 `SpecularNeighbor.reflection_motion`，默认从线性反射图估算。骨骼或顶点变形的镜头需要由渲染端提供对应的表面运动矢量。

### 先累积直接镜面，再做空间降噪

反光随相机移动时，单帧降噪可能把随机光线样本变成逐帧变形的亮斑。要启用原始镜面处理，把上面采集脚本中的配置调用改为：

```python
objects = configure_specular_capture(
    scene, out, raw_direct=True, replace_compositor=True, reindex_objects=True
)
```

从这批新采集的分层 EXR 处理同一个连续镜头：

```shell
python -m phymeo_rendering.adapters.cycles_sequence captures filtered --mode raw-first
python -m phymeo_rendering.adapters.cycles_sequence captures spatial-only --mode raw-first --strength 0
```

宿主程序需要 OIDN 2.x 的 CPU 运行库，将环境变量 `PHYMEO_OIDN_LIBRARY` 指向本机库文件，并确保同版本的 CPU 插件和依赖可加载。第一条命令默认取当前帧和前后各两帧。它使用深度、法线、物体编号、粗糙度和反射运动检查相邻帧中的匹配点，用局部亮度波动估计可信度，跨帧估计线性 HDR 直接镜面的局部亮度。把对齐后的亮度变化作为增益施加到当前帧的原始镜面，保留单帧采样的高频分布，以免空间降噪把混合产生的亮点误当成纹理。物体边缘与深度、法线或粗糙度突变处会降低增益权重。之后加入当前帧的原始间接镜面，一起进行带辅助通道的 OIDN 空间降噪，最后加回当前帧的其余光照。缺帧和切镜会中断历史。

第二条命令使用相同的原始光线和同一个空间降噪器，便于查看关闭跨帧累积的效果。用 `--history-radius` 指定每侧最多借用几帧。没有原始直接镜面和辅助通道的已有采集可继续使用默认的 `post-first` 模式。

### 在景深轮廓上稳定单个物体的直接镜面高光

镜头使桌面轮廓虚化时，一个像素可以同时覆盖木面和背景。调用 `configure_specular_capture(..., object_cryptomatte=True)` 可在 EXR 中记录每像素占比最高的六个物体。对单个目标使用 `read_object_coverage(path, object_name)` 读取其覆盖率。超过六层重叠时，更低排名的贡献可能缺失。

```python
from phymeo_rendering.adapters.cycles_passes import read_object_coverage
from phymeo_rendering.coverage_specular import filter_coverage_specular

coverage = read_object_coverage(path, object_name)
# direct 是已按像素覆盖率预乘的目标物体线性直接镜面，可由独立的物体光照层提供。
# 将同一镜头邻帧的预乘反射和覆盖率用相同坐标重投影到当前帧。
neighbors = [(aligned_direct, aligned_coverage, visibility_mask, 1.0)]
filtered = filter_coverage_specular(direct, coverage, neighbors, support=edge_band)
corrected_beauty = beauty + (filtered - direct)
```

`visibility_mask` 标记邻帧里仍看得见同一表面的像素，需剔除出画、被遮挡、新露出和跨镜头的历史。`edge_band` 是当前画面中需处理的边带，取值 0 到 1。混合像素中，其他物体也可能有反光，输入时须先分离目标物体的反射贡献。把整幅镜面图乘上物体覆盖率会混入其他反光，并使已经预乘的目标反光再次衰减。将结果加回线性底图后再做显示变换。

## 将线性 HDR 帧输出为 AgX 显示图像

安装 `phymeo-rendering[color-management]`，并提供与制作工程一致的 `config.ocio` 和 LUT 目录。完成景深或时间累积后，对每帧的场景线性 RGB 调用一次显示变换。同一段视频可共用一个处理器。

```python
from phymeo_rendering.color_management import OCIODisplay

film = OCIODisplay("colormanagement/config.ocio", display="sRGB", view="AgX",
                   look="AgX - Medium High Contrast")
rgb8 = film.apply_rgb(scene_linear_rgb, exposure_ev=-0.42)
```

`scene_linear_rgb` 是 H × W × 3 浮点数组，原色须与配置的 `scene_linear` 角色一致。使用线性 EXR 或完成曝光还原的 HDR 数据。普通 RGB8 捕获已经过显示编码。输出为可直接保存的 RGB8。

### 从原生 Vulkan 的两档曝光恢复 HDR

当材质组合只提供 RGB8 捕获时，在同一个场景用 `clip` 模式渲染长、短两档曝光。下面的示例从现有 `scene`、`frame`、`camera` 和 GPU 库路径开始。制作动画时可以复用两个会话。每对捕获要固定同一物理帧、相机、抖动和光圈采样位置；各对恢复成线性 RGB 后才能在时间或光圈样本间累积。

```python
from contextlib import ExitStack, closing
import numpy as np

from phymeo_rendering import StudioRenderer
from phymeo_rendering.color_management import recover_clip_brackets
from phymeo_rendering.outputs import Channel
from phymeo_rendering.pipeline import CaptureRequest, RenderPath

gains = (2.0, 0.125)  # 线性乘数，从长曝光到短曝光
request = CaptureRequest(camera, RenderPath.RASTER, (Channel.RGB,))
with ExitStack() as stack:
    sessions = []
    for gain in gains:
        renderer = StudioRenderer(library_path=library_path, size=(camera.width, camera.height),
                                  display_transform="clip", exposure=gain)
        sessions.append(stack.enter_context(closing(renderer.open_scene(scene))))
    images = []
    for session in sessions:
        plane = session.capture(frame, request).planes[0]
        images.append(np.frombuffer(plane.data, np.uint8).reshape(camera.height, camera.width, 3))

scene_linear_rgb = recover_clip_brackets(images, gains)
rgb8 = film.apply_rgb(scene_linear_rgb, exposure_ev=-0.42)
```

传入每档相对于场景辐射亮度的有效增益。如果灯光与环境统一缩放了一个存储系数，需将每档渲染器曝光乘上该系数。恢复得到的浮点值近似同一瞬间的一次线性曝光，带有 RGB8 量化误差。某一颜色通道在所有档位都饱和时，返回最短曝光的上限值 `1 / gains[-1]`，它仅指示亮度至少接近此值。若需测量更亮的高光，需再拍一档更短的曝光。

## 木纹、金属高光与细边的采样

### 在资产转换阶段校正纹理方向

`phymeo_rendering.box_projection` 为刚体烘焙提供带正负方向的 BOX 投影，依赖 NumPy。坐标和法线要在同一物体空间内。先对坐标应用材质的纹理变换，再用 `box_projection(positions, normals, blend=0)` 取得三套 UV 和对应权重。单面映射可按三角形法线选主轴，在接缝处分开顶点。

有圆角时，可以对目标图集的每个纹素计算表面坐标和法线，再调用 `sample_box(linear_image, positions, normals, blend=0.2)`。此函数先分别读取三个投影方向的周期纹理，再混合采样值。输入是 H × W × C 的线性浮点数组。颜色先解码 sRGB，粗糙度保留线性值，切线法线在统一的目标切线空间中解释并归一化。打包图集时要为斜视过滤和低分辨率 mip 留出保护边。此过程需要在转换资产时执行，不会自动改写已有 glTF。

### 在原生 Vulkan 渲染时过滤材质

重建原生库和匹配的 SPIR-V 后，向 `StudioRenderer` 传 `texture_filtering="footprint", texture_max_anisotropy=8`。这会对常驻的不透明场景启用自动 mip 选择和各向异性采样，支持软件阴影和光线查询。各向异性上限可选 1、2、4、8 或 16。默认仍为 `legacy`。直接使用 `NativeBackend` 时还需 `resident=True`。

颜色在线性空间过滤。粗糙度按四次方再平均，法线保留平均方向和长度信息，用未分辨的局部法线变化近似加宽底层与清漆高光。MSAA 边界用覆盖范围内的质心插值。反射命中使用投影锥近似纹理覆盖范围，无法完整描述曲面产生的光线发散。这里的材质过滤独立于透明介质的联合场采样。每个不透明 FP32 贴图图集最多 256 MiB，设备还需容纳其他资源。调用 `session.diagnostics()["device"]["resident_filtering_info"]` 核对实际加载的 mip 数、各向异性上限和字节数。

### 对高反差边缘补拍子像素

下面的函数复用上节的两档曝光会话。使用独立、无渐进历史的 `clip` 捕获，在关闭会话之前调用。传入包含镜头采样的 `lens_cameras` 可同时处理景深。省略时使用针孔相机。

```python
from phymeo_rendering.edge_supersampling import capture_edge_supersampled

with ExitStack() as stack:
    sessions = []
    for gain in gains:
        renderer = StudioRenderer(
            library_path=library_path, size=(camera.width, camera.height),
            display_transform="clip", exposure=gain,
            texture_filtering="footprint", texture_max_anisotropy=8,
        )
        sessions.append(stack.enter_context(closing(renderer.open_scene(scene))))
    linear, stats = capture_edge_supersampled(
        sessions, frame, camera, exposure_gains=gains,
        scale=2, tile_size=48, contrast_threshold=0.12, reconstruction="tent",
    )
rgb8 = film.apply_rgb(linear, exposure_ev=-0.42)
```

首遍定位高反差像素，第二遍按区域放大相机分辨率重新着色。每档曝光恢复到线性空间后再重建像素。`tent` 在 2 倍时沿每个轴用 [1, 3, 3, 1] / 8 加权，分块边缘使用多拍的一圈邻域。默认 `box` 仅平均像素内部的子样本。`scale=1` 只拍首遍，`contrast_threshold=0` 直接全幅补采，适合首遍漏掉细线的情况。

`stats["refined_pixels"]` 是融合像素数。实际着色预算按 `(pilot_pixels + high_res_pixels) × lens_samples × exposure_count` 估算，密集纹理可能触发全幅补拍。该工具适合离线输出，只处理当前帧的 RGB，不累积历史，也不重建深度或实例编号。

## 不透明场景的间接光、遮挡与反射重建

在配套原生库和 SPIR-V 上，使用 `profile="strict"` 和 `texture_filtering="footprint"`。需要支持硬件光线查询的 Vulkan 设备。旧版默认值保持不变。下面三种灯光设置复用同一组模型、曝光和相机。

| `indirect_mode` | 每个漫反射着色点的行为 | 适用场景 |
| --- | --- | --- |
| `none` | 使用未遮挡的环境漫反射 | 快速预览或重建用基底 |
| `ambient_occlusion` | 16 条余弦分层射线估计环境可见率，只替换环境漫反射 | 观察接触部位、盒角、凹槽的遮挡 |
| `occluded_bounce` | 每条首程射线命中后评估局部照明，漫反射表面可再续一程。终点漫反射使用 4 个环境可见性样本，镜面环境使用波瓣中心方向的遮挡 | 颜色反弹、粗糙金属与清漆内壁 |

旧的 `diffuse_bounce` 仍可用于原单次漫反射路径和渐进模式。新模式用于独立不透明捕获，不与透明介质或渐进模式混用。天空按低频漫反射辐照度乘几何可见率近似。定向光和面光源继续使用各自的阴影射线。不要再把一张 AO 图乘到整个画面上。纯金属的漫反射权重为零，需要 `reflection_mode="rough_specular"` 才能获得周围物体的反射。

### 单遍多通道与 GPU 重建

使用 [GpuLightingRenderer](src/phymeo_rendering/gpu_lighting.py) 打开一个镜头的渲染会话。需要 NumPy、新版原生库及同次构建的 SPIR-V，显卡需支持 Vulkan 硬件光线查询、图形与计算共用队列，以及 4× MSAA 的 RGBA32F 可采样附件。该入口固定使用不透明常驻场景、纹理足迹过滤、两程遮挡反弹和粗糙反射。设备或着色器不匹配会直接报错。旧版 RGB8 的 capture 接口保持原行为。

```python
from phymeo_rendering.gpu_lighting import GpuLightingRenderer

renderer = GpuLightingRenderer(
    library_path=library_path, shader_directory=library_path.parent,
    device_index=device_index, studio=studio, panel_samples=16,
    rough_reflection_samples=4, texture_prefilter_sigma=0.8,
)
with renderer.open_scene(scene) as session:
    rgba = session.capture(frame, camera, reset=True)
    linear = rgba[..., :3]  # 未裁剪的场景线性 RGB，未乘相机曝光
    stats = session.diagnostics()["lighting"]
```

连续帧在同一个会话内拍摄。以下示例复用 temporal 扩展提供的相机抖动序列。也可以自行给出实际主点偏移，GPU 计算着色器本身无需 OpenCV。

```python
from phymeo_rendering.temporal_aa import jitter_camera, jitter_offset

with renderer.open_scene(scene) as session:
    for i, (frame, camera) in enumerate(shot):
        lens = jitter_camera(camera, i)
        rgba = session.capture(frame, lens, jitter=jitter_offset(i),
                               reset=(i == 0), spatial=.87, temporal=.64, aa=.76)
        linear = rgba[..., :3]
```

- `jitter` 是相机已应用的主点偏移量，单位为像素，范围为 ±0.5。若使用景深，传入 `lens_cameras=实际光圈相机序列`，它包含全部样本，首个样本提供几何引导。每个光圈样本只遍历一次画面，4× MSAA 和光圈平均都在 GPU 内完成。大图按不重叠的 512×512 区域提交，之后跨区做全幅滤波。
- `spatial`、`temporal` 和 `aa` 分别控制空间降噪、分层历史和整图抗锯齿，范围均为 0 到 1。关闭三项并传零抖动可取得原始图。相机切镜、非连续跳帧、瞬移或改变采样方案时传 `reset=True`。世界、epoch、分辨率变化和时间回退自动重置。运动补偿依赖刚体位姿，镜中物体的独立运动与形变仍依赖历史拒绝。
- 一次着色输出基底与深度、带符号间接光差量与粗糙度、带符号反射差量与实例槽、世界法线与有效性。滤波按材质和几何分层执行。抗锯齿另用局部颜色范围约束历史，倒角处只在同实例、深度相符且邻域支持对应法线时放宽匹配。CPU 每个刚体实例只需额外提供一个 4×4 重投影矩阵。
- 返回 H×W×4 的 float32 数组，第四通道为该像素复用的最大历史权重。显示变换和编码由调用端处理。仅在调试时调用 `session.read_layers()`，它额外读回 H×W×4×4 的线性原始数据。实例槽从 1 开始，对应 `scene.instances` 的顺序，背景为 0。常规路径每帧只回传 16 字节/像素。诊断中的 `samples` 为光圈数，`tiles` 为所有光圈的分块总数，`history_used` 表示本次允许历史参与，具体权重见第四通道。
- 显存按全幅分配。仅四个多采样附件、深度、当前与空间滤波缓冲、双份历史和结果缓冲约需 544 字节/像素，另需场景、常驻目标和读回内存。分块限制每次提交的工作量，无法降低这些全幅缓冲的容量。最大分辨率还受单个存储缓冲区容量限制。

#### 控制光线查询成本

`GpuLightingRenderer` 的默认档 `ray_budget="full"` 保留原有采样数和采样位置。底材与清漆在同一命中点共用面光遮挡结果，每个发光面、每个采样点独立记录一位。命中点变化时清空，不跨像素或帧借用。两个表面层的光照响应与各自的 GGX 采样仍独立计算。没有覆盖贡献的辅助线程在纹理与法线导数完成后退出。

需要加快离线输出时，可以在创建渲染器时指定 `ray_budget="adaptive"`。下例使用与上节相同的镜头及场景。

```python
renderer = GpuLightingRenderer(
    library_path=library_path, shader_directory=library_path.parent,
    device_index=device_index, studio=studio, panel_samples=16,
    rough_reflection_samples=4, ray_budget="adaptive",
)
with renderer.open_scene(scene) as session:
    linear = session.capture(frame, camera, reset=True)[..., :3]
    stats = session.diagnostics()["lighting"]
```

| 每盏面光的采样位置数 | 主表面 | 漫反射第一、二次命中 | 粗糙反射命中 |
| --- | ---: | ---: | ---: |
| full，panel_samples=16 | 16 | 16 | 16 |
| adaptive，panel_samples=16 | 16 | 4 | 16 |
| adaptive，panel_samples=64 | 64 | 4 | 64 |

`adaptive` 按光路选择面光网格。漫反射沿原有 16 个方向发射，在反弹点改用固定 2×2 网格，采样点不随时间漂移。面光和 GGX 两组多重重要性采样权重都使用实际网格大小。主表面、镜面、清漆反射路径和天空可见性方向数量保持原值。诊断中的 `primary_panel_samples`、`diffuse_panel_samples` 和 `glossy_panel_samples` 表示预算，实际查询次数还受背光、遮挡、覆盖以及层间复用影响。

自适应档需要配套原生库及着色器，要求 `panel_samples` 为 16 或 64，不能叠加已有的分离次级网格。原来的主 8×8、次 2×2 配置仍可用 `full` 加 `secondary_area_light_grid=2`。小型高亮光源、细遮挡和主要靠间接光照明的场景可能有局部差异，需要严格复现时使用 `full`。这两个档位只适用于不透明 GPU 光照入口。

#### 在发射次级光线之前复用上一帧的采样

长镜头中，先用上节的配置建立对照，再打开 `reuse_lighting=True`。它只适用于原生 Vulkan 不透明光照，支持 `full`、`adaptive` 两档，默认关闭。需同步重建原生库与着色器。保持同一个场景会话，切镜、跳帧、传送或改变采样方案时传 `reset=True`。

```python
renderer = GpuLightingRenderer(
    library_path=library_path, shader_directory=library_path.parent,
    device_index=device_index, studio=studio, panel_samples=16,
    ray_budget="adaptive", reuse_lighting=True,
)
with renderer.open_scene(scene) as session:
    for index, (frame, camera) in enumerate(shots):
        rgba = session.capture(frame, camera, reset=index == 0)
        stats = session.diagnostics()["lighting"]
```

- 直接光、面光遮挡与材质每帧更新。先求直接光与 GGX 反射响应，再决定是否追踪反弹路径。反射响应的浮点求和顺序有变化。要求严格复现原版时保留默认配置。
- 以 16×16 像素区域交替刷新。片元从当前世界坐标投到本帧首个光圈，再用实例矩阵重投影到上帧。仅接受上一帧未滤波、由真实光线生成的带符号光照差量。已复用过的像素下一帧必须重新追踪。两个原有的原始光照与空间滤波缓冲交替使用，不新增全幅历史图。
- 必须同时满足完整采样覆盖、实例一致、深度和法线接近、粗糙度接近、直接光稳定等条件。标称运动任一轴超过 2 像素即重算。镜头或物体发生变化时仅考虑复用漫反射，粗糙反射和清漆反射重新追踪。静止表面的纯间接光突变可能晚一帧刷新，后续时序滤波仍有独立历史。
- 首帧、主动重置、世界或 epoch 改变、时间回退、分辨率或光圈样本数改变时清空历史。传 `temporal=0` 即使开启 AA 也会禁止本帧采样复用。图像的第四通道仍是后处理历史权重。
- `reuse_enabled` 表示会话选项，`reuse_active` 表示本帧可以尝试复用。仅需调试时，先调用 `session.read_layers()`，再读 `session.diagnostics()["lighting"]["reused_pixels"]`，可得本帧至少一个光圈复用过采样的可靠像素数。该值与节省的光线数或耗时比例不同，常规采集没有额外设备回读。快速运动、细密几何和频繁切镜会降低收益。

#### 先剔除被挡住的表面，再调度光线任务

在上例的 `GpuLightingRenderer(...)` 中加上 `ray_scheduling="compact"` 即可启用两项优化。用 `session.diagnostics()["lighting"]["ray_scheduling"]` 核对当前模式。该选项只影响原生 Vulkan 不透明光照，可独立搭配 `ray_budget` 与 `reuse_lighting`。更改调度后需重开场景。

| ray_scheduling | 光照执行方式 | 选用依据 |
| --- | --- | --- |
| `forward`（默认） | 按原有绘制顺序着色 | 兼容原有调用和旧版库，也可用作对照 |
| `depth` | 先为每个 MSAA 样本确定最近深度，再在光栅阶段计算可见表面的光照 | 遮挡多，显存有限 |
| `compact` | 在 `depth` 的基础上，将可见表面的光线任务压缩、分组并在 GPU 上间接派发 | 间接光和粗糙反射开销占比较高 |
| `wavefront` | 将镜面反射、漫反射求交、命中着色与结果累加分开调度 | 次级光线多、命中与未命中路径开销差别明显 |

深度预处理用严格小于测试写入深度和模板。第二遍只让深度相等且模板有效的样本通过，随后清除对应模板位，保持共面时先绘制者优先。相机看不见的几何仍保留在光线查询加速结构里，可以投影、反射和参与间接照明。

`compact` 在光栅阶段保留纹理导数和法线计算。每个像素只合并着色输入逐位一致、覆盖相容的样本，轮廓处最多保留四份任务。天空直接写入结果。其余任务按有无清漆、是否完整覆盖分成四组，每组按需派发。每份任务负责同一可见表面的整组光线，保留像素坐标、随机种子和样本合成顺序。队列长度无需回读 CPU。计算与光栅阶段的浮点舍入可能略有差异。

`depth`、`compact` 和 `wavefront` 需配套编译原生库和着色器，设备需支持 4× MSAA 的 D32 浮点深度与 8 位模板。队列模式还需五个 4× RGBA32F 颜色附件及相应的计算资源。相对 `depth`，额外的颜色附件约占 64 字节/像素，`compact` 的任务和结果缓冲区按最大 512×512 分块复用，合计最多约 80 MiB，另有 64 字节队列头。能力不足时会报告错误，可显式改用 `depth` 或 `forward`。画面遮挡很少时，额外光栅和访存也可能抵消收益。

#### 次级光线波前调度与自适应漫反射

```python
renderer = GpuLightingRenderer(
    library_path=library_path, shader_directory=library_path.parent,
    device_index=device_index, studio=studio, panel_samples=16,
    ray_budget="adaptive", reuse_lighting=True,
    ray_scheduling="wavefront", lighting_resolution="full",
)
```

- `ray_scheduling` 决定任务怎样分配给 GPU。波前模式先计算直接光，检查时序缓存，再分开派发镜面和漫反射任务。漫反射按 16 个角度分层独立求交，只有命中项进入着色队列。最终按原采样顺序累加。同一个工作组按方向的八个象限重排，保留邻近像素的空间局部性。镜面任务内部仍逐个采样 GGX，漫反射末次反弹在命中着色阶段完成。
- `ray_budget` 决定面光采样网格。`lighting_resolution` 独立控制漫反射空间采样，默认 `"full"` 保留每个可见表面的采样序列。计算阶段的浮点运算顺序可能产生细小数值差异。用 `session.diagnostics()["lighting"]` 核对三个选项。
- 仅在 `ray_scheduling="wavefront"` 下可选 `lighting_resolution="adaptive"`。在同实例、全覆盖、近共面且法线和材质相近的 2×2 区域，以左上角的入射漫反射供整组使用。每个像素仍按自身材质和视角计算最终响应。粗糙度低于 0.30、金属度高于 0.20、覆盖混合、边界不完整或可能复用历史的区域保留独立采样。直接光、镜面和清漆反射始终保持原空间分辨率。平坦漫反射区域较少时，判定开销可能抵消收益。明亮且局部变化快的间接光建议使用 `"full"`。
- 继续使用最大 512×512 的光栅分块，计算时细分为最大 128×128 的子块。每次漫反射命中只保存实例、三角形与两个 32 位重心坐标。着色时原位写回辐射亮度，省去逐射线保存位置、方向和完整材质。三个临时缓冲区合计最多约 26.25 MiB 加 128 字节队列头。GPU 直接读取队列长度，无需增加 CPU 往返。设备需支持额外一个计算存储缓冲区。旧版库可选择原有模式。

#### 波前反射和间接光预算

用下面的配置保留主表面的面光、反射方向数及抗锯齿，只调整光线命中其他物体后的计算。需要一并构建当前的原生库和着色器。新档位仅适用于 `ray_scheduling="wavefront"`、`panel_samples=16` 或 `64`，且不能同时指定较小的 `secondary_area_light_grid`。

```python
renderer = GpuLightingRenderer(
    library_path=library_path, shader_directory=library_path.parent,
    device_index=device_index, studio=studio, panel_samples=16,
    rough_reflection_samples=4, ray_scheduling="wavefront",
    ray_budget="balanced", reuse_lighting=True, timing="stages",
)
with renderer.open_scene(scene) as session:
    rgba = session.capture(frame, camera, reset=True)
    t = session.last_timing()
    print(t["gpu_ms"], t["stages_ms"])
```

| `ray_budget` | 每盏面光的反射命中采样数 | 每盏面光的漫反射命中采样数 | 漫反射命中的 GGX 求积点 |
|---|---:|---:|---:|
| `adaptive` | 与主表面相同 | 4 | 8 |
| `adaptive_glossy` | 4 或主表面采样数 | 4 | 8 |
| `adaptive_indirect` | 与主表面相同 | 2 | 2 |
| `balanced` | 4 或主表面采样数 | 2 | 2 |
| `paired` | 2、4 或主表面采样数 | 2 | 2 |
| `variance` | 2、4 或主表面采样数 | 2 | 2 |
| `realtime` | 2、4 或主表面采样数 | 2 | 2 |

- 反射按材质粗糙度、清漆和底层反射响应、局部覆盖情况分成两组。窄镜面、高贡献的锐利反射和强反射边界保留完整面光网格。启用历史复用后，同一实例的直接光变化还可触发加采样。两组复用同一块任务内存，额外使用一个 16 字节的间接派发头。`glossy_panel_samples` 在此模式下为 `None`，可查看 `glossy_panel_sample_range` 的两个端点。
- 漫反射默认保留 16 个首跳方向，启用下文的 `interleaved` 后可减少。每次命中按像素、方向和种子选取一对面光对角点和一对 GGX 节点。底材和清漆共用遮挡结果。多重重要性权重沿用原始网格，样本贡献按抽取概率补偿。低反照率表面可以概率终止第二跳，存活概率至少为 50%，仅对后续贡献补偿。切镜时继续传 `reset=True`。
- 在 `session.diagnostics()["lighting"]` 中，`diffuse_brdf_samples_per_panel` 表示漫反射命中的 GGX 求积点数。主表面和反射命中通常为 8 点，`realtime` 下配对的粗糙反射命中可降为 4 点。在小而亮的光源、近距离反射、强间接光和动态遮挡场景中，建议与 `adaptive` 对照高光、半影和间接光噪声。需要全部原始采样时使用默认的 `full`。空间共享由 `lighting_resolution` 独立控制。

`paired` 仅适用于 `reflection_cache="queue_only"`。在 `balanced` 的基础上，当且仅当有两个光圈视图、跨帧历史有效并发生运动时，未受保护的反射命中对同一面光分别计算 2×2 网格的两条对角线。保留全部反射光线、GGX 求积点和原有多重重要性权重。首帧、重置帧、静止帧及其他光圈样本数沿用 `balanced`。两个视图落在不同表面时会有近似误差。

#### 粗糙反射中的孤立亮点

对暗色桌面上的明亮倒影，使用 `ray_budget="variance"` 可以按局部波动分配反射方向，并启用保边滤波。同步更新原生库和着色器，保留原有的默认预算。沿用上例的设备、场景与相机时可传入以下配置。

```python
renderer = GpuLightingRenderer(
    library_path=library_path, shader_directory=library_path.parent,
    device_index=device_index, studio=studio, panel_samples=16,
    rough_reflection_samples=4, ray_scheduling="wavefront",
    ray_budget="variance", reuse_lighting=True, reflection_cache="queue_only",
    diffuse_scheduling="split", diffuse_reuse="interleaved", timing="total",
)
```

- 面光网格沿用 `paired`。上一帧原始反射的中心与上下左右四个像素给出亮度方差。通过实例、深度、法线、粗糙度与底色检查后，按相对于底色的标准差分配方向。低于 3% 的区域每层用 2 条，高于 18% 的区域用 8 条，其余用 4 条。局部差异也可能来自真实边界。这里只用历史决定采样量，场景变化时继续计算当前反射。
- 首帧、重置、禁用时序复用、覆盖不全或受保护的反射保留每层 4 条的追踪配置。两个符合配对条件的光圈视图在非保护、全覆盖表面错开采样方位。各区域独立决定采样数，高噪声画面可能增加总开销。切镜时传 `reset=True`。
- 历史可用且有运动时，未受保护的全覆盖粗糙反射使用同一组 8 个 GGX 分层的前 2、4 或 8 个方向。分别打散半径和方位，错开底材、清漆与双光圈方向。粗糙度低于 0.20 的层保留原方向序列。
- 在同一视图内，先把各像素本帧的反射命中和天空权重分别归一化，再复用附近相容表面的入射光。全覆盖时检查相隔两像素的四个轴向邻居，未配对视图另查四个对角邻居。检查实例、深度、法线、粗糙度和中间遮挡。缺失邻居的权重保留在中心。`realtime` 配对时，部分覆盖的表面可从相邻的同表面完整样本补充估计。接收点使用自身的材质与环境项。这样能减少偶发尖峰，但近距离倒影或遮挡边缘仍可能产生局部偏差。
- 运动中一个像素覆盖多个表面时，在合成前分别检查未受保护的粗糙反射。若某个命中占该层正命中贡献的 70% 以上，随占比增加逐渐压低相对底色异常高的正增量。负增量和直接光保持原值。这个近似有偏，可能减弱只由单条光线采到的真实边缘高光，需结合高采样参考检查。
- `spatial` 控制后续滤波强度。先在 3×3 邻域识别孤立点和紧凑亮簇，再沿亮线方向检查两端是否延续。只将缺少支持的正反射增量在相容表面内按 5×5 对称权重分摊，剩余信号走 3×3 保边滤波。底色不参与分摊，但极短的真实亮线仍可能变软。设为 0 可关闭后续空间滤波。`session.read_layers()` 返回本帧反射采样合成之后、后续空间与时序滤波之前的信号。
- `variance` 与 `realtime` 还按像素覆盖范围估计平滑顶点法线的变化，与法线贴图方差合并，调整底材与清漆的高光宽度。主表面使用屏幕导数，次级命中沿光锥估算三角形内的法线变化。设备支持标准 4× MSAA 位置时，未使用法线贴图的部分覆盖曲面可在覆盖样本的平均位置重建着色法线。深度与覆盖判定保持原样。极窄亮线仍可能漏采。默认 `full` 不启用这组优化。
- `session.diagnostics()["lighting"]["variance"]` 汇总本次所有光圈视图的低、高方差任务数和相对于每层 4 条的方向数变化。`saved_rays`、`added_rays` 按分配的方向计数，包含清漆层。剔除无效方向后实际发出的光线数见 `lighting["cache"]["rays"]`。此模式仅使用 `queue_only`，复用已有队列空间和统计字段。

#### 窄高光抗锯齿

在上述 `variance` 或 `realtime` 配置的 `GpuLightingRenderer` 中加上 `specular_aa="adaptive"`。默认值为 `"off"`。需要标准 4× MSAA 采样位置，并配套重建原生库、可见性和光照计算着色器。

- 对没有颜色、粗糙度或法线贴图的曲面，按几何法线变化、底材和清漆粗糙度、光源方向或面光边界挑选像素。根据风险在两个或四个位置分别计算直接光和阴影，再在线性空间平均。方向光还会在各自区域内积分 GGX 高光，避免针尖状亮点从采样位置之间漏掉。
- 方向光下覆盖两个采样点时只使用这两个位置。覆盖一个或三个点时保留一次可见性计算，按实际覆盖区域积分高光。面光单独触发时只处理完整覆盖。深度胜出样本发生变化时放弃细分。切线附近、无效导数和贴图表面沿用原有过滤。环境贴图和二次反射仍使用中心位置，倒影的运动估计保持原样。
- `session.diagnostics()["lighting"]["subpixel"]` 提供 `two_point_jobs`、`four_point_jobs` 和 `extra_shadings`。额外表面着色次数等于两点任务数加三倍四点任务数。这个数不包含 GGX 积分的纯算术取样，也不代表反射光线数。密集的抛光曲面和小光源可能增加成本，建议用实际镜头比较开关两档。

**运动曲面与网格接缝**　使用 `specular_aa="adaptive"`、非零整色 AA 和逐帧变化的相机抖动。将刚性连接的子网格挂到同一个场景节点，独立运动的部件各用自己的节点。渲染器扣除相机抖动后，把当前像素投到上一帧。在两个 3×3 邻域的可见节点、深度和中心粗糙度等检查通过时，允许跨子网格复用最终颜色。混合覆盖样本仍不提供漫反射或镜面历史。

运动时，当前帧和历史帧均采用限制在相邻样本范围内的二次插值。接近半像素位置时过渡到线性插值。混合覆盖时根据上一帧的采样位置衰减修正。运动分支的历史权重最高为 2/3，随速度和局部亮度差异降低。位移小于 0.045 像素时保留近静止路径，达到每帧 24 像素或邻域检查失败时回到常规校验。切镜时传入 `reset=True`。更新时请重建时序着色器。详见[运动高光验证](plans/2026-12-14-native-specular-stability.md)。

**间接光孤立亮点**　`variance` 和 `realtime` 的空间滤波会独立检查间接漫反射和粗糙镜面增量。只用同一实例上法线、深度和底色相近的有效邻点判断孤立异常。粗糙镜面在支持稀疏时还要求两个相对方向的邻点一致。该操作是对显示用间接光的有偏估计，极小的真实间接亮点也可能被削弱。设置 `spatial=0` 可以关闭空间过滤，`session.read_layers()` 仍返回未过滤的通道。

#### 移动倒影与反射历史

在上述 `GpuLightingRenderer` 中设置 `reflection_motion="adaptive"`。需要 `reuse_lighting=True`、`ray_scheduling="wavefront"`、`reflection_cache="queue_only"`、`ray_budget="variance"` 或 `"realtime"`，以及 `rough_reflection_samples=4`。可与 `specular_aa="adaptive"` 同时使用。请一起重建原生库、缓存着色器和时序着色器。

| 模式 | 行为 |
|---|---|
| `"off"`（默认） | 沿接收面取历史，不分配倒影记录 |
| `"diagnostic"` | 记录独立运动和几何校验结果，使用原有历史权重，便于对照 |
| `"adaptive"` | 用刚体变换和局部切平面估计虚像运动。命中可靠时沿倒影取镜面历史，遮挡变化时抑制过期倒影进入整色抗锯齿。粗糙、微弱或多物体混合的反射优先沿接收面滤波 |

后两种模式在首帧、光圈视图数变更、相机标识变化或检测到大幅跳变时清空历史。自动判断依赖视角和场景尺度，剪辑切镜时请显式传 `session.capture(..., reset=True)`。多光圈共用第一视图的运动记录，底材和清漆分别投票、共用一份镜面历史。形变、环境贴图和强曲率反射没有独立的精确运动解。

调试时在采集结束后调用 `m = session.read_reflection_motion()`，得到独立的 `float32[H,W,2,4]`。常规采集不回读这份数据。仅开启记录时，额外的两帧命中记录和诊断区每像素共占 96 字节，720p 约 84.4 MiB。更高分辨率需核对设备存储缓冲区上限。

- `m[...,0,:]` 依次是接收面的横纵位移、倒影的横纵位移。单位是像素，方向为上一帧减当前帧，包含采样抖动。无有效记录时请勿将零向量解释为静止。
- `m[...,1,:]` 依次是实际镜面历史权重、实际整色历史权重、判定码和主导命中实例槽号。槽号从 1 开始，0 表示无命中，与场景中的实例编号可能不同。
- 判定码 0 表示匹配通过，1 无历史，2 接收面无效，3 无记录，4 置信度不足，5 命中改变，6 投影或表面不匹配，7 距离或粗糙度不匹配，8 亮度变化，9 关闭时序滤波，10 沿接收面滤波。判定码描述倒影追踪，回退或诊断时原有历史仍可能有权重。

#### 双光圈视图的实时采样

将上例改为 `ray_budget="realtime"`。它与 `variance` 的配置要求相同，使用 `wavefront`、`reuse_lighting=True`、`queue_only` 和每层 4 条基础反射光线。主面光使用 16 或 64 点，不单独降低次级面光网格。两个模式共用上述亮点处理。着色器和原生库需配套构建。

- 仅在有两个光圈视图、历史可用且发生运动时进一步分摊采样。16 点主面光在全覆盖、未混合的任务上按 8+8 分配。保留 64 点主面光及边缘混合任务的原采样数。未保护的配对反射命中按 4+4 分配 GGX 节点，符合条件的 2×2 次级天空网格按 2+2 分配。权重仍按完整提议分布计算。
- 配合下文的 `interleaved` 可减少低贡献表面的间接光方向数。近景虚焦、两视图遮挡不同或细小光源可能增加噪声。首帧、切镜重置、静止、关闭历史或视图数不为 2 时回到 `variance` 的采样方式。单视图节省了第二次渲染，同时也失去双视图光圈景深。用 `timing="total"` 和实际的 `capture` 墙钟耗时分别检查 GPU 成本和帧率。

#### 拆分漫反射命中着色与复用间接光

双光圈动画可以把第二跳命中的表面单独排队，再选择是否共享首个光圈样本的漫反射。下例沿用已有的场景、镜头和灯光，`lenses` 为同一帧的两个光圈视图，`jitter` 为这两个视图共同的主点偏移。

```python
import numpy as np

renderer = GpuLightingRenderer(
    library_path=library_path, shader_directory=library_path.parent,
    device_index=device_index, studio=studio, panel_samples=16,
    rough_reflection_samples=4, ray_scheduling="wavefront",
    ray_budget="balanced", reuse_lighting=True, reflection_cache="queue_only",
    diffuse_scheduling="split", diffuse_reuse="interleaved", timing="stages",
)
with renderer.open_scene(scene) as session:
    out = np.empty((camera.height, camera.width, 4), dtype=np.float32)
    for frame, camera, lenses, jitter, cut in shots:
        rgba = session.capture(frame, camera, lens_cameras=lenses,
                               jitter=jitter, reset=cut, out=out)
        consume(rgba)
        print(session.last_timing()["stages_ms"]["shade"])
```

- `diffuse_scheduling="fused"` 为默认调度。`"split"` 把第二跳三角形命中放入独立队列，跳过已终止及只看到天空的路径，保存原有方向、分层采样序号与浮点权重。计时中的 `shade` 覆盖两次着色。在 128×128 的满块上额外预留约 52 MiB 临时显存，所有图块复用。显存紧张时可单独关闭拆分。
- 新选项要求 `wavefront`、`reuse_lighting=True` 及任一非 `off` 的反射队列模式。只用漫反射优化时选择 `queue_only`。需同时更新原生库和着色器。只想对照调度收益时用 `split` 与 `standard` 组合。
- `split` 搭配 `balanced`、`paired`、`variance` 或 `realtime` 和 16 点主面光时，每次光栅提交最多处理 64 个 128×128 计算子块。整幅图能放下时每个光圈视图只提交一次，超过时按 1024×1024 分块。其他配置保留 512×512 的光栅分块。计时的 `submissions` 统计提交次数，`calls["shade"]` 统计实际处理的计算子块数。

| `diffuse_reuse` | 间接光采样策略 |
|---|---|
| `standard`（默认） | 使用原有的隔帧区域刷新规则。 |
| `aperture` | 第二个光圈视图可以复用首个视图同一像素新计算的漫反射。要求投影偏差在 0.75 像素以内，表面、深度、法线、粗糙度和直接光相符。 |
| `adaptive` | 在同一图块内允许查找最多偏移 3.5 像素的投影点，轮廓不匹配时回退。对标称位移小于 0.25 像素的历史点放宽抖动检查。 |
| `interleaved` | 在 `adaptive` 基础上，仅当恰好有两个视图且历史有效并发生变化时，根据漫反射响应与 MSAA 覆盖率给低贡献表面分配互补的 8+8 个方向，`realtime` 下为 4+4 个方向。高贡献表面保留每个视图 16 个方向。 |

对于同一位置，互补采样在 `realtime` 下合计覆盖 8 个方向，其他预算合计覆盖 16 个方向。视差、遮挡、纹理和材质变化可能使两个视图看到不同位置，局部结果会有差异。单个视图的部分方向样本不能供另一个视图或下一帧直接复用。光圈内共享不计入 `read_layers()` 后报告的 `reused_pixels`。切镜请传 `reset=True` 以清除跨帧历史。需要关闭光圈共享和历史复用时传 `temporal=0`。

`out` 是可选的 CPU 结果缓冲。使用自有内存、可写、对齐且 C 连续的原生 `float32` 数组。同步消费可按上例复用。异步编码时每个在途帧独占一块缓冲，读完才能覆写。省略 `out` 时每次返回独立数组。

新版原生库在复制 RGBA 时同时检查四个分量是否有限，检查耗时计入 `hostcopy`。旧库继续由 Python 检查整帧。若数值无效，`capture` 报错并丢弃历史，调用者应放弃该帧缓冲中的内容。

#### 反射命中队列和跨帧缓存

对于粗糙反射和清漆，一批光线中有些只看到天空，有些要计算材质、阴影与环境光。可以先求交，只将需要着色的三角形命中点放进 GPU 队列，再按原采样顺序合成两层反射。用 `queue_only` 单独测量这项调度改动，随后和开启缓存的方式比较。场景中移动物体很多时，历史检查和访存可能超过减少着色所节省的时间。

```python
renderer = GpuLightingRenderer(
    library_path=library_path, shader_directory=library_path.parent,
    ray_scheduling="wavefront", reuse_lighting=True, ray_budget="balanced",
    panel_samples=16, rough_reflection_samples=4,
    reflection_cache="combined", timing="stages",
)
with renderer.open_scene(scene) as session:
    for i, (frame, camera) in enumerate(shots):
        rgba = session.capture(frame, camera, reset=i == 0)
        stats = session.diagnostics()["lighting"]["cache"]
        print(session.last_timing()["stages_ms"]["glossy"], stats)
```

| `reflection_cache` | 反射处理 |
|---|---|
| `off`（默认） | 保持原调度及已有的静止场景复用，兼容旧版库，无新增缓存或计数器 |
| `queue_only` | 拆分反射命中着色并统计工作量，不保存新反射历史 |
| `temporal` | 验证上一帧同一像素的天空未命中记录，并在当前所有三角形命中都通过检查时复用整组入射光 |
| `hits` | 逐条查询当前交点，仅复用匹配的命中点光照 |
| `combined` | 启用天空复用和整组检查，部分匹配时仍可逐命中点复用 |

除 `off` 外均要求 `wavefront`、`reuse_lighting=True` 和配套的原生库及着色器。反射与漫反射分时使用同一块临时存储，每层支持 1 至 4 条粗糙反射光线。更多采样可用 `off`。原有漫反射复用和最终时序滤波独立运行。

- 历史以光圈样本序号和像素为索引，仅供下一帧全覆盖表面使用。相同镜头和静止接收面只检查移动物体的新旧范围。镜头或接收面变化时，只有当前光线避开全场景包围盒才可复用天空未命中记录。其余方向重新查询最近交点。天空颜色按当前方向计算。
- 使用实例、粗糙度、法线、视线、深度和直接光筛选候选。对三角形检查实例与图元编号、重心坐标、命中物体运动及遮挡变化。命中点缓存保存半精度线性入射光。当前帧重新应用材质响应、环境差值与清漆权重。移动遮挡采用保守包围盒，在宽面光源下允许投影移动量小于光源较窄半径 3% 的近似。高频纹理、间接天空遮挡和快速变化的高光仍可能产生单帧误差。
- 切镜或运动不连续时传 `reset=True`。回退帧、切换世界或代次、分辨率与镜头数量变化会清空历史。`temporal=0` 禁用历史读写。复用过的反射记录不续期。超出前两个光圈样本的视图仅做命中排队，设备单缓冲区容量不足时缩减至一个样本，连一个也容纳不下会报错。
- 每个缓存光圈样本需 `宽 × 高 × (16 + 32 × 每层光线数)` 字节，另有 32 字节计数器。1280×720、两组光圈、每层 4 条约需 253.1 MiB。仅排队时这块缓冲区为 32 字节。计数器与最终图像一起读回。
- `rays` 与 `saved_traversals` 分别计入队反射中有效方向总数和跳过的最近交点查询数。`triangle_hits` 与 `saved_shades` 是命中总数和省掉的着色次数。`temporal_checks/reuses` 统计候选组和成功复用入射光的完整组，纯天空不计入成功组。`hit_checks/reuses` 仅统计逐命中点路径，和完整组互斥。使用 `saved_shades / triangle_hits` 衡量总着色复用比例。分母为零时跳过计算。`lenses` 和 `bytes` 表示分配的历史样本数和完整缓存缓冲区字节数。

- `readback_bytes` 仍表示图像字节数。`cache_readback_bytes` 单列统计回读量。每项计数器为每帧 32 位无符号数，极大分辨率叠加大量镜头时，超过 4,294,967,295 的计数会回绕，不能据此计算复用率。

#### 读取 GPU 帧耗时

在创建渲染器时选择 `timing="off"`（默认）、`"total"`（每次提交首尾时间戳）或 `"stages"`（分阶段）。计时适用于四种调度模式。开启时设备队列须支持 Vulkan 时间戳，缺少支持会明确报错。计时池属于当前会话，只在启用时创建，使用原有栅栏读回。调用 `session.last_timing()` 可取得上次成功采集的独立字典，读取不会提交新任务。`read_layers()` 不覆盖这份结果。

| 字段 | 含义 |
|---|---|
| `gpu_ms` | 所有分块、光圈样本提交内的时间之和，含 GPU 回读复制，不含提交间的主机空档 |
| `stages_ms`、`calls` | 各区间的毫秒数和计时间隔数量。只列出本帧执行的区间，`total` 只有 `span`，合并着色用 `fused` |
| `host_ms` | 原生采集、上传、录制、提交、栅栏等待、计时查询、主机映射复制。等待与 GPU 执行重叠 |
| `submissions`、`stamps` | 提交次数和时间戳个数 |
| `timestamp_valid_bits`、`timestamp_period_ns` | 设备计数器有效位数和每个计数对应的纳秒数 |

在波前调度中，`direct` 包括主表面着色和任务分发，`glossy` 合计两组反射，`intersect`、`shade`、`gather` 分别对应漫反射首次求交、命中着色及后续反弹、有序累加。时间戳之间包含同步和流水线重叠的影响。性能验收建议使用 `total`，用 `stages` 定位慢帧。若要统计用户等待时间，在 Python 端单独测量 `session.capture()`。

### 三遍采样与 CPU 重建对照


复用前文的 `scene`、`frame`、`camera`、`library_path`、`gains` 和 `film`。安装 `temporal` 和 `color-management` 扩展。对三遍使用完全相同的底层资产、光照、曝光、镜头、随机种子、输出分块与采样数。执行多个镜头时，可依次渲染每一遍并缓存线性帧，从而避免在显存中常驻六个曝光会话。

```python
from contextlib import ExitStack, closing
import numpy as np
from phymeo_rendering import StudioRenderer
from phymeo_rendering.edge_supersampling import capture_edge_supersampled
from phymeo_rendering.lighting_resolve import resolve_lighting
from phymeo_rendering.outputs import Channel
from phymeo_rendering.pipeline import CaptureRequest, RenderPath

def render_layer(indirect_mode, reflection_mode):
    with ExitStack() as stack:
        cameras = []
        for gain in gains:
            renderer = StudioRenderer(
                library_path=library_path, shader_directory=library_path.parent,
                size=(camera.width, camera.height), profile="strict",
                exposure=gain, display_transform="clip",
                texture_filtering="footprint", texture_max_anisotropy=8,
                texture_prefilter_sigma=0.8,
                indirect_mode=indirect_mode, reflection_mode=reflection_mode,
            )
            cameras.append(stack.enter_context(closing(renderer.open_scene(scene))))
        image, stats = capture_edge_supersampled(
            cameras, frame, camera, exposure_gains=gains, scale=2,
            contrast_threshold=0, reconstruction="tent", max_capture_pixels=512**2,
        )
        if reflection_mode == "rough_specular":
            request = CaptureRequest(camera, RenderPath.RASTER,
                                     (Channel.INSTANCE_ID, Channel.FORWARD_DEPTH))
            planes = {p.channel: p.data for p in cameras[0].capture(frame, request).planes}
            shape = (camera.height, camera.width)
            ids = np.frombuffer(planes[Channel.INSTANCE_ID], np.uint32).reshape(shape)
            depth = np.frombuffer(planes[Channel.FORWARD_DEPTH], np.float32).reshape(shape)
            return image, ids, depth
        return image

reference = render_layer("none", "environment")
indirect = render_layer("occluded_bounce", "environment")
beauty, ids, depth = render_layer("occluded_bounce", "rough_specular")
linear, history, stats = resolve_lighting(reference, indirect, beauty, ids, depth)
rgb8 = film.apply_rgb(linear, exposure_ev=-0.42)
```

三个输入都是完整的非负线性 HDR 帧。内部保留间接光替换和镜面替换的正负差值。空间滤波按实例、深度、底图亮度以及可选法线和粗糙度限制邻域，优先分散孤立亮点，保护连续亮线。只需处理反射时，直接调用 `reflection_denoising.denoise_reflections(indirect, beauty, ids, depth)`。当前实现由 Vulkan 采样，NumPy 与 OpenCV 在 CPU 上执行重建。分块上限适用于 `capture_edge_supersampled`，不改变单独的 `session.capture`。高分辨率和耗时着色器宜从小块开始，根据实际设备调整。

### 动画中复用历史

```python
from phymeo_rendering.temporal_aa import jitter_camera, jitter_offset
from phymeo_rendering.rigid_motion import rigid_screen_motion

# 每个镜头开始前设置 history = None 和 previous = None。
camera = jitter_camera(nominal_camera, index)
# 用这台相机执行上述三遍，并读取同一姿态的 ids、depth。
motion = expected_depth = None
if previous is not None:
    motion, expected_depth = rigid_screen_motion(
        scene, frame, camera, previous[0], previous[1], ids, depth)
linear, history, stats = resolve_lighting(
    reference, indirect, beauty, ids, depth, history=history,
    motion=motion, projected_depth=expected_depth, jitter=jitter_offset(index),
    shot=shot_name)
previous = frame, camera
```

使用独立的镜头历史，切镜、曝光或资产变化时清空。刚体运动向量投影到前一帧，含相机主点抖动。无效、出画和遮挡区域不直接复用。镜中物体有独立运动时，主表面的运动只是一阶近似，需依靠亮度匹配和邻域裁剪拒绝历史。直接使用 `temporal_aa.temporal_antialias` 也可以只做整帧时序抗锯齿。

### 资产侧的补充

- `texture_prefilter_sigma` 为原始贴图纹素单位的高斯标准差，范围 0 到 4，默认 0。可用于细密重复纹理。该选项在上传时对线性颜色、粗糙度四阶和法线矩进行周期预过滤，过大会损失文字与小图案。
- `micro_bevel.micro_bevel(mesh, width_m=0.0004, angle_deg=35)` 为硬边局部细分并调整着色法线，返回可导出的几何数据。它保留原剪影和 UV，跳过已有平滑过渡，使用前应评估三角形增量。
- `surface_optics.conductor_f0(eta, k)` 将导体各 RGB 通道的折射率和消光系数换算法向反射率。`clearcoat_from_ior(base, ior=1.5)` 匹配中性清漆的法向反射。掠射角仍按现有 IOR 1.5 近似，未引入光谱渲染。

## 摄影渲染 API

`StudioRenderer` 默认拍摄 1440 × 810 图像，每盏矩形灯 16 个采样点。它在所选 Vulkan GPU 上优先使用硬件光线查询和 4× 颜色 MSAA。设备缺少光线查询时，同一块 GPU 改用着色器遍历 BVH 计算阴影；颜色采样能力独立检查。工作室 HDR、两盏软箱、曝光 7.0 和 `pbr-neutral` 显示变换沿用同一套设置。运行需要配套的原生库、SPIR-V 和 `phymeo-rendering[ibl]`。带纹理的场景还需 `textures` 依赖。换设备后可先运行 `python -m phymeo_rendering.doctor --library <原生库路径> --device-index 0`。[驱动检查与三种摄影档](docs/quickstart-zh.md#在新设备上检查驱动)

```python
from contextlib import closing
from phymeo_rendering import StudioRenderer
from phymeo_rendering.outputs import Channel
from phymeo_rendering.pipeline import CaptureRequest, RenderPath

renderer = StudioRenderer(library_path=library_path)
with closing(renderer.open_scene(scene)) as session:
    camera = renderer.camera("main", frame.key, camera_pose)
    image = session.capture(frame, CaptureRequest(camera, RenderPath.RASTER, (Channel.RGB,)))
```

[家庭餐厅资产展示示例](examples/film_home_showcase.py)从本地家居资产包按编号选前十类，各取编号最小的 GLB，在同一间餐厅内运镜 30 秒。影片以 2880×1620 渲染，每灯采样 64 次，开启 4× MSAA，再在线性显示光空间按面积缩到 1440×810。摄影窗景与扫描材质用作布景；焦点随镜头从餐厅全景移到餐桌和玄关，利用渲染深度计算景深。

### 训练与测试相机查看器

**旁观已有仿真。** 在训练或测试进程中创建 `LiveSceneViewer`，在已有物理循环中发布被接受的 `SceneFrame`。用浏览器打开该进程输出的本机地址，即可跟随最新画面。打开第二个标签页、在一个标签页冻结画面、切换相机或关闭网页，均由物理循环继续决定仿真进度。场景名、机位和可用通道由数据源提供。

```python
from phymeo_rendering import LiveSceneViewer, StudioRenderer
from phymeo_rendering.outputs import Channel

# scene 是已有的 VisualScene。两个回调分别根据当前 SceneFrame 返回标定 Camera。
with LiveSceneViewer(
    scene,
    cameras={"wide": wide_camera, "tool": tool_camera},
    camera_labels={"wide": "全景", "tool": "工具相机"},
    channels=(Channel.RGB, Channel.FORWARD_DEPTH, Channel.INSTANCE_ID),
    renderer_factory=lambda: StudioRenderer(library_path=library, device_index=gpu),
    title="操作策略验证",
) as monitor:
    print(monitor.url, flush=True)
    for frame in accepted_scene_frames():
        monitor.publish(frame)
```

这里的 `accepted_scene_frames()` 代表调用方已有的仿真循环。在物理线程采样位姿并构造不可变帧，镜头回调从传入的该帧计算外参。渲染线程只在浏览器请求图像时捕获所选机位和通道。较慢的浏览器可以跳过中间发布，适合在线检查；完整训练记录仍由采集端保存。每个发布进程有自己的 URL，在其他机器上查看时可通过 SSH 将服务的本机端口转发到相同的本地端口。

[启动后台仿真监看示例](examples/open_simulation_monitor.cmd) 演示如何接入两个不同的 MuJoCo 物理场景。它们复用同一网页和原生渲染路径。[完整发布循环](examples/view_background_simulation.py) · [公共 API](src/phymeo_rendering/live_viewer.py)

**回放与手动单步。**
Windows 下双击 [启动查看器](examples/open_training_viewer.cmd) 可在本机浏览器查看八工位回放。这个入口使用本项目已有的 Python 3.13 环境、Vulkan 库和回放资产。在终端运行同一脚本并附加 `--scene panda` 可查看双 Panda 的总览与两个腕部镜头，`--scene eight-live` 可查看现场推进的八个物理环境。用 Ctrl+C 关闭启动窗口中的服务。其他设备可用环境变量 `PHYVIEW_DEVICE`、`PHYVIEW_LIBRARY` 选择显卡和原生库，也可直接运行 [Python 入口](examples/view_training.py)。

默认暂停在总览。数字 0 返回总览，1–8 切换已注册的近景，空格播放或暂停，左右方向键单步。回放可拖动时间轴或输入帧号，现场仿真只支持当前帧和向前单步。RGB、深度、实例 ID 都从选中镜头按需采集。深度使用镜头固定的米制范围映射到灰度，实例使用稳定的颜色编码。训练代码通过原生 `Capture` 读取数值平面。页面上的采集时间包含位姿更新与原生读回，首次切入工位还包含打开该渲染场景的时间。

其他训练任务可将数据源工厂传给 [ViewerServer](src/phymeo_rendering/viewer.py)。工厂创建、`describe()`、`capture(camera_id, frame_index, channel_id)` 和 `close()` 在同一个线程执行。`describe()` 提供机位、通道、帧范围和采样频率；`capture()` 返回显示 PNG、实际帧索引、仿真秒数和采集毫秒数。[三个源的适配示例](examples/_training_view_sources.py) 演示如何校验相机和仿真帧。

### 按设备容量准备场景

在安装有原生 resident Vulkan 后端的环境，`prepare_scene` 查询所选 GPU 和当前着色器的几何、颜色／粗糙度数组、法线数组限额。它在第一次上传前选定一套显示资产，整段回放和所有相机共享。已经满足限额的场景直接使用原对象。原有 `open_scene(scene)` 仍执行严格上传。

```python
# 每个元素是一对绑定同一物理帧的 (SceneFrame, Camera)。
plan = renderer.prepare_scene(
    scene, usage="film", cameras=shot_list,
    preserve_detail=(gripper_node_id,), cache_dir=cache_directory,
)
with closing(renderer.open_scene(plan)) as session:
    for source_frame, source_camera in replay:
        frame, camera = plan.bind_view(source_frame, source_camera)
        rgb = session.capture(frame, CaptureRequest(camera, RenderPath.RASTER, (Channel.RGB,)))
```

| 用途 | 资源选择和输出 |
| --- | --- |
| `sensor`（默认） | 要求原始网格、贴图和帧身份；超出预算时报告失败。适用于训练标签和需要与源几何逐像素对照的观测。 |
| `film`、`preview` | 只有超预算时才允许生成派生资源。两者采用相同的容量规则，使用传入机位的真实内参、分辨率和节点位姿分配网格细节。深度和实例轮廓对应本次选定的几何。 |

`preserve_detail` 接受节点、网格、材质或整数实例 ID。选中实例的网格和材质会被保护，复用同一资源的其他实例也保留对应细节。若关注的是夹指轮廓或椅背细杆，可用 `preserve_meshes=(mesh_id,)` 单独锁定网格，木纹贴图仍参与容量分配。刻字、测量标记等需要原始纹理的对象可用 `preserve_materials=(material_id,)`。相机权重使用所给机位中投影包围盒的最大跨度，仅用于分配三角形。遮挡、纹理清晰度和最终轮廓仍需在成片上检查。

`plan.report` 可直接写入 JSON。它列出设备、适配前后的唯一与实例化几何成本、各网格的内容哈希与双向表面距离采样，以及两个独立纹理数组的带边界字节数、每张派生图的原始和选定尺寸。网格与贴图写入派生缓存，源文件保留。影像适配依赖可用 `pip install "phymeo-rendering[prepare]"` 安装。指定的预算、保护对象或图层数无法同时满足时，准备调用会说明哪一项超限。

在 RTX 4060 Laptop 上的三组验收可用[严格模式对照脚本](examples/verify_scene_preparation.py)和[三十件巡游](examples/film_home_collection.py)复现。

| 场景 | 实测结果 |
| --- | --- |
| 十件餐厅，`--case ten` | 含布景 332,777 个三角形。三个机位的 RGB、正向深度、实例 ID、有效掩码与直接打开原场景逐字节相同。 |
| 三十件房间，`--preview` | 含布景从 1,018,749 降到 524,259 个三角形，保留全部 210 个实例。40 层颜色／粗糙度数组从 250.8 降到 127.8 MiB，29 层法线数组原样保留。13 个实际机位覆盖全部 30 件物体。椅背在三个高度都能区分五根竖条和中间四道缝。 |
| 双 Panda，`--case robots` | 120 个实例共享 58 份网格。两个回放状态各采集一次总览和两个腕部视图，四个输出平面与原场景逐字节相同。运动臂更新时，静止臂腕部视图中的自身 ID 与深度保持一致。 |

在装有 NumPy、Pillow 和 OpenCV（`cv2`）的 Python 环境中运行，并将带 libx264 的 FFmpeg 和 ffprobe 放入 PATH。传入 `--assets`、`--cache`、`--output`、`--library` 和 `--device-index` 可复现。加 `--preview` 可输出同机位静帧、轮廓误差和景深参考；加 `--motion-check` 可先录一秒餐桌特写，检查运镜中的稳定性。三个模式可分别指定输出目录。

[三十件家居巡游](examples/film_home_collection.py)使用相同的命令行路径参数，另需 VTK 生成展示网格。一个常驻场景同时加载前三十个类别，镜头在料理台、早餐架、餐桌、玄关和书桌之间移动。它使用深焦与空间超采样保留椅背竖条和小物件边缘。`--preview` 输出章节静帧与三十件物品的带时间索引图；完整模式录制 30 秒，并记录每件模型在抽检镜头中实际覆盖的像素。

高采样影片可用 `StudioRenderer(library_path=library_path, panel_samples=64)`。`size=(宽, 高)` 设置相机默认尺寸，`studio=` 接受自定义灯光。已有标定相机可以直接传给 `CaptureRequest`，保留其尺寸、焦距和主点。`area_light_grid=8` 同样选择每盏灯 64 个样点。[公共接口](src/phymeo_rendering/photography.py)

原生 Vulkan 可用 `AreaEmitter` 定义最多八盏单面圆盘灯或矩形灯。两个正交半轴以米为单位，叉积指向出光方向。`radiance` 是线性 RGB 辐亮度。下面的灯朝下照射，一层平滑的透明涂层覆盖在粗糙的非金属底色上。

```python
from dataclasses import replace
from phymeo_rendering import StudioRenderer
from phymeo_rendering.assets import CoatedMaterial
from phymeo_rendering.photography import studio_lighting
from phymeo_rendering.studio import AreaEmitter

key = AreaEmitter(position_m=(0., 0., 1.5), half_u_m=(.35, 0., 0.),
                  half_v_m=(0., -.35, 0.), radiance=(4., 3.6, 3.2), shape="disk")
studio = replace(studio_lighting(), emitters=(key,))
finish = CoatedMaterial("oiled-wood", (.13, .05, .02), metallic=0., roughness=.32,
                  coat_weight=.36, coat_roughness=.16)
renderer = StudioRenderer(library_path=library_path, profile="strict", studio=studio,
                          reflection_mode="rough_specular", rough_reflection_samples=4)
```

把 `finish` 绑定到场景实例后，底层和清漆按各自的粗糙度进行一次近场反射查询。命中时使用场景表面的着色，未命中时使用环境。`rough_reflection_samples` 的范围是每层 1–16，增加样本会增加 GPU 耗时。此模式需要支持硬件光线查询的常驻 Vulkan 后端和配套着色器。

[Panda 抓取回放与同机位布光对照](results/r1/README.md)展示 R1 的两个归档姿态、固定及腕部相机，以及自研 Vulkan 的局部采集。

[Panda 默认运动预览与实测影片](examples/preview_stable_lighting/README.md)使用逐像素 HDR 漫反射、面积灯软阴影、短程环境遮蔽和轮廓抗锯齿。

[星海图 R1 轮式双臂机器人材质版](results/galaxea-r1/galaxea-r1-studio.mp4)展示三舵轮弧线行驶、停车展臂与夹爪开合。可同帧比较原厂模型配色、海蓝烤漆、缎面连杆与橡胶胎面。[材质前后对照](results/galaxea-r1/finish-comparison.png) · [原配色影片及复现](examples/galaxea_r1/README.md) · [Panda 抗锯齿局部对照](results/film-aa/finger-comparison.png)

[观看 Panda 抓取视频](results/panda-movies/README.md)，包括摄影棚全景、同步布光对比、木纹工作台全景与近景、同一方块的红漆与铜色金属对比。

[打开本地影片页](results/index.html)。用同一段十秒真实抓放切换车间日光、双面积灯和摄影棚材质；点“搬运方块”可直接看夹指、金属反射和桌面投影。另有八世界同步回放与推 T 近景。[Panda 画质及延迟](results/r2/README.md) · [训练相机](results/r3/README.md) · [八世界资源和独跑对照](results/r4/README.md)

## 七个板块

G1 输入合同已接通。仓库根目录下设置 `$env:PYTHONPATH=(Resolve-Path rendering/src).Path`，运行 `python -m unittest discover -s rendering/tests -v` 可验证资产声明、场景引用、位姿组合和相机曝光。两帧使用同一张[自制标定桌](tests/fixtures/g1/README.md)，在无图形设备环境下即可检查腕部转动前后的解析投影。同一份夹具也用于 R0 真机采集。

G2 把同一张标定桌的两帧交给拍摄会话。请求可以只取深度或实例 ID，也可以连同 RGB 和有效掩码一起取。`ValidatedRenderSession` 检查实际返回帧的相机、时间、通道顺序和场景实例身份。[集成测试](tests/integration/test_backend_contract.py)用两个人工像素检查读回和发布流程；R0 再用同一公共接口检查完整设备帧。

| 板块 | 开发入口 | 谁负责什么 |
| --- | --- | --- |
| 外观资产 | [assets.py](src/phymeo_rendering/assets.py) | `Mesh` 引用以米为单位的网格，`Material` 描述不透明表面的线性底色、金属度、粗糙度。`TexturedMaterial` 按 TEXCOORD_0 读取带内容哈希的本地 sRGB 贴图。 |
| 场景与帧 | [scene.py](src/phymeo_rendering/scene.py) | `VisualScene` 保存静态资产、实例、节点绑定和方向光。`SceneFrame` 只发布这一帧的节点世界位姿、来源标识和时间。多个实例可共享同一网格。 |
| 标定相机 | [cameras.py](src/phymeo_rendering/cameras.py) | `Camera` 表示一次曝光，包含内参、已解析的世界位姿、分辨率、裁剪面与帧标识。固定机位与腕部机位共用这一类型。 |
| 渲染路径与阶段 | [pipeline.py](src/phymeo_rendering/pipeline.py) | `CaptureRequest` 选择相机、光栅或路径追踪、所需通道。`PassPlanner` 是原生后端的扩展点，将请求翻译成有序阶段，例如可见性、阴影、光照或光线积分，最后按通道导出。 |
| 后端与图形设备 | [公开后端合同](src/phymeo_rendering/backends/__init__.py) · [原生](src/phymeo_rendering/backends/native.py) · [SAPIEN](src/phymeo_rendering/backends/sapien.py) | 两种后端通过同一合同打开场景和拍摄。自研路线在此拥有网格上传、缓冲区、纹理、着色器、命令提交、屏障及读回；当前实现为 Vulkan 离屏光栅。SAPIEN 路线把整次拍摄交给它自己的设备与管线，用于首图和对照。 |
| 图像输出 | [outputs.py](src/phymeo_rendering/outputs.py) | `Capture` 打包标定、来源帧和各个 `ImagePlane`。当前约定主机拥有的连续字节，分别表示 sRGB、米制前向深度、整数实例 ID 或有效掩码。查看器、文件编码器和训练消费端从这里取结果。 |
| 外部数据适配 | [adapters/](src/phymeo_rendering/adapters/__init__.py) | `SceneSource` 提供静态清单及动态帧序列。程序创建的桌面、保存的运动轨迹、Phymeo 已发布的物理状态都是候选来源；轴系、单位、连杆与视觉资产映射由对应适配器处理。 |

## 贯穿各板块的一次拍摄

1. 调用方从数据源取得 `VisualScene`，用所选后端的 `open_scene(scene)` 建立会话。资产身份、实例绑定或灯光改变时更新静态清单及其 `key`。
2. 数据源提供一个 `SceneFrame`。帧键记录静态场景键、世界、重置代次、发布修订、tick 和相位。将节点世界位姿与实例局部位姿组合，可得到网格世界位姿。对于腕部摄像机，用同帧手腕位姿与安装外参得到曝光位姿。
3. 调用方把此次曝光和所需通道组成 `CaptureRequest`。会话用 `supports(request)` 检查请求的完整组合；`capture(frame, request)` 应核对场景键和曝光帧键，成功时返回同源的 `Capture`。未实现的能力必须显式拒绝。消费完毕后调用 `close()` 释放该会话持有的资源。

自研后端内部可为光栅组织「可见性 → 阴影 → 材质光照」，为路径追踪组织「加速结构准备 → 射线积分 → 累积」。显示变换只作用于颜色。深度按相机朝前方向计量，缺失值为正无穷；物体 ID 为正整数，背景为零。当前两种光栅都以主机拥有的字节发布传感通道；SAPIEN 路径追踪发布 RGB。设备张量互通和跨帧累积留到后续验证。

## 从程序场景规划一次曝光

以下示例可以直接在基础包上运行。它读取一个程序创建的帧，打印一份原生光栅的阶段表。

```python
from phymeo_rendering.adapters import AuthoredSceneSource
from phymeo_rendering.cameras import Camera
from phymeo_rendering.outputs import Channel
from phymeo_rendering.pipeline import CaptureRequest, DefaultPassPlanner, RenderPath
from phymeo_rendering.scene import FrameKey, Pose, SceneFrame, VisualScene

key = FrameKey("table-v1", "studio", 0, 0, 0, "authored")
frame = SceneFrame(key, time_s=0.0, nodes=())
source = AuthoredSceneSource(VisualScene("table-v1", (), (), ()), (frame,))
exposure_frame = next(source.frames())
camera = Camera(
    id="front", frame_key=exposure_frame.key, world_pose=Pose(),
    width=640, height=480, fx_px=500.0, fy_px=500.0,
    cx_px=320.0, cy_px=240.0, near_m=0.1, far_m=5.0,
)
request = CaptureRequest(camera, RenderPath.RASTER, (Channel.RGB, Channel.FORWARD_DEPTH))
print([stage.value for stage in DefaultPassPlanner().plan(request)])
```

从仓库根目录可用 `python -m pip install ./rendering` 单独安装本包。安装可选参考端和编译自研 Vulkan 后端的命令见[R0 复现说明](results/g3/README.md)。下一批 G4 接入真实 Panda 回放和可追溯的视觉资产。
