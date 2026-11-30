# 黄昏采石场挖掘机影片

本例的[复现脚本](../../examples/film_excavator_quarry.py)从外部 Modelica 资产目录的 `resources/excavator/Visualizers` 读取13个DXF部件，使用 Phymeo `StudioRenderer` 的原生 Vulkan 后端制作60秒、1920×1080、30 fps展示影片。源文件不作修改，视频、网格和贴图缓存均放在传入的输出目录。

## 内容及范围

- 连续的抬臂、斗杆/铲斗联动、上车回转及回位。六段镜头分别为低机位开场、履带特写、液压/工作臂、侧向动作全景、驾驶室/活塞杆特写和高位环绕。
- 177万三角面的履带底盘经焊接和二次误差简化，展示网格保留约18万面；优化后的13个部件共约29.7万面。含地面及附加细节的场景约34.3万面、70个实例。
- 2880×1620原生拍摄后在线性显示光中缩至1920×1080，4×颜色MSAA，每盏面积灯64样点，硬件光线查询阴影、环境光照和受支持光滑金属表面的单次反射，PBR Neutral显示变换。
- 源DXF只提供机械部件。驾驶室、配重/发动机罩、格栅及场景石块是为展示增加的几何。玻璃使用反光不透明材质，未实现透射。动画为铰点约束的展示运动，未声称液压动力学、履带行走或土体接触仿真。
- 实拍HDR保持随镜头变化的空间方向，远景使用同一张高分辨率全景。近景采用扫描地面及颜色调整，并在远处与实拍地面衔接。HDR太阳盘按后端辐亮度范围压限，直接日光另用方向光表示。
- 音效由脚本合成发动机低频、液压声和环境声，不使用第三方录音。

## 环境资源

[Quarry 01](https://polyhaven.com/a/quarry_01)，Sergej Majboroda，CC0。资源目录内准备 `quarry_01_2k.hdr`（照明）和 `quarry_01_4k.hdr`（可见远景）。

[Aerial Rocks 02](https://polyhaven.com/a/aerial_rocks_02)，CC0。2K JPG分别命名为 `diff.jpg`、`rough.jpg`、`nor_gl.jpg`。脚本生成色调调整后的干燥地面和减弱的法线图，原始下载文件保持不变。

HDR下载地址格式为 `https://dl.polyhaven.org/file/ph-assets/HDRIs/hdr/2k/quarry_01_2k.hdr`，4K将两处 `2k` 改为 `4k`。地面地址格式为 `https://dl.polyhaven.org/file/ph-assets/Textures/jpg/2k/aerial_rocks_02/aerial_rocks_02_diff_2k.jpg`，另两张将 `diff` 改为 `rough`、`nor_gl`。

## 复现

需要本分支源码、与源码匹配的原生DLL和SPIR-V、NumPy、Pillow、OpenCV、SciPy、VTK，以及提供libx264/AAC的FFmpeg和ffprobe。本例不调用Blender或SAPIEN渲染画面。

从仓库根目录启动，下面的路径用本机实际目录替换。先检查 `--device` 对应的Vulkan设备，实际影片使用RTX 4060 Laptop GPU，设备索引1。

```powershell
$env:PYTHONPATH="$PWD\rendering\src;$PWD\rendering\examples"
python -B rendering/examples/film_excavator_quarry.py --source <包含resources的模型目录> --assets <上述HDR和JPG所在目录> --output <派生输出目录> --library <配套phymeo_native.dll> --device 1 --preview --width 960 --height 540
python -B rendering/examples/film_excavator_quarry.py --source <包含resources的模型目录> --assets <上述HDR和JPG所在目录> --output <派生输出目录> --library <配套phymeo_native.dll> --device 1
python -B rendering/examples/film_excavator_quarry.py --output <派生输出目录> --finalize
```

正式图像以5秒为目标保存为H.264分段，文件名包含该次拍摄的开始帧。中断时先用ffprobe核对已完整关闭片段的实际帧数，再用 `--start <下一帧编号>` 继续。若混合保留多次拍摄的片段，在输出目录用 `assembly-order.json` 明确列出所有片段文件名，顺序就是最终时间轴，核验总数必须为1800帧。缓存目录应专用于同一组源资产；替换模型时使用新的资源缓存和输出目录。

`--finalize` 逐段解码计数、拼接、加入合成音效，再完整解码成片。输出包括中文名MP4、实际成片镜头总览、成片预览和JSON核验记录。核验要求1800帧、30 fps及60秒时长。主臂、斗杆与铲斗在601个时间点的铰点一致性另已核对，最大位置差约3.7×10⁻¹⁵ m；这不构成动力学或碰撞验证。

GPU调用只在拍摄线程执行。不可变主机像素交给一个后台工作线程处理，与下一次拍摄重叠；按原始帧号写入编码器。FFmpeg限制为4个编码线程。本机16GB内存下应顺序执行拍摄进程；多进程同时简化大底盘和创建GPU场景曾触发内存不足与设备丢失，不作为支持的执行方式。
