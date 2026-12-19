# 星海图 R1 · 三舵轮与双臂回放

## 流水线分拣

输送带每次进给 320 mm，到站停带。固定相机拍摄夹取位，按画面中央区域的颜色选箱。橙色方件送入 A 箱，蓝色六角件送入 B 箱。右上角小窗显示当次抓拍和选定的料箱。R1 夹起工件，放进对应料箱的下一个空位，随后松爪。

影片采用 H.264 编码，分辨率为 1280×720，帧率为 30 帧/秒。输送与抓放使用运动学回放，夹臂遵循 R1 官方 URDF 的关节限位。检查夹持力和打滑需另做动力学仿真。

使用下方的模型和环境配置，从仓库根目录运行以下命令。可用 `--order hex,block,hex,block` 复现换序上料。

```powershell
python -B -m galaxea_r1.sorting --asset-dir artifacts/rendering/galaxea-r1-assets --cache-dir artifacts/rendering/galaxea-model-cache --output artifacts/rendering/my-sorting-video --frames 540 --device-index 1 --validation
```

## 装配车间的 A → B 取放

在 04 号工位，R1 从 A 治具夹起橙色三孔工件 P4，抬高 145 mm，平移约 311 mm 后落到 B 治具。约在 3.7 秒夹紧、5.6 秒经过两治具之间、8.4 秒松开。夹爪开始接近前先拍车间全景，此后三个动作共用同一个固定近景。台面、工具、料架、工位铭牌和混凝土地面均为场景内的几何或材质。

这段操作采用 R1 官方 URDF 的关节限位与逆运动学。闭合间距按夹指网格和 56 mm 宽工件的倒角标定。夹持期间由夹爪位姿带动工件，松开后工件停在承托面。摩擦力、夹持载荷和滑移仍需动力学验证。

两盏矩形面积灯与车间 HDR 环境共同照明。

使用下方的模型来源与环境配置，从仓库根目录运行：

```powershell
python -B -m galaxea_r1.workshop --asset-dir artifacts/rendering/galaxea-r1-assets --cache-dir artifacts/rendering/galaxea-model-cache --output artifacts/rendering/my-workshop-video --device-index 1 --validation --verify-shadows
```

## 行驶与双臂展示

影片长 8 秒。开场用地面半米刻度交代底盘行驶，约 3.6 秒切至双臂和夹爪，约 6.3 秒切至后侧全景。两个行驶段合计 1.14 米，车身累计转向约 20°。每个舵轮的偏角和滚动量分别由该轮的位置、滚动半径和底盘曲率求出。

场景使用原版 R1 的官方 URDF 和 34 个视觉链接。影片沿预设关节轨迹做正向运动学回放，展示底盘、躯干、双臂与夹爪的协调运动。灯光来自车间 HDR 环境和两盏矩形灯。原配色版本保留 URDF 声明的颜色，所有链接使用非金属表面和 0.65 粗糙度。[模型来源与几何转换](SOURCES.md) · [环境贴图署名](../materials/NOTICE.md)

### 材质设计

摄影棚版使用为展示设计的 PBR 参数。胸壳和底盘上色为海蓝烤漆，双臂用象牙白漆，腰部和腕部搭配钛色、石墨色与小面积香槟金属。涂层的宽高光、金属的环境反射和夹爪聚合物的哑光都由同一组灯光产生。公开模型没有提供实机表面测量值。

亮面版沿用摄影棚版的配色。双臂与夹爪背部的白色漆面粗糙度从 0.41 降到 0.24，头罩从 0.40 降到 0.23。镜窗和镜圈仍使用各自的粗糙度。为了让转动时的高光顺着壳体曲面移动，九个外壳部件在连续、同向的相邻三角面之间按角度加权计算着色法线。24° 以上的折边、镜窗纹理接缝和独立零件各自保留边界。第 143 帧的头罩上沿、前臂圆弧最便于对照。

三只车轮只在原网格外半径 70 mm 的连续胎圈使用深炭色橡胶，轮毂使用较浅的涂层。头部贴图按 CAD 中心距 120 mm 的两处镜孔定位，分别控制镜窗、边圈和壳体的底色与粗糙度。贴图坐标绑定在零件上，保留原顶点位置、法线、三角形与实例 ID。

## 运行示例

先按上面的模型来源说明检出固定版本，并准备已启用轮廓采样的[稳定 Vulkan 渲染包](../preview_stable_lighting/README.md)。环境需要 NumPy、Pillow、FFmpeg 和 ffprobe，新建网格缓存还需 fast-simplification 0.2.0。以下命令从仓库根目录运行，按本机 Vulkan 枚举选择设备序号。模型缓存可重复使用，每次拍摄指定新的输出目录。

```powershell
$env:PYTHONPATH = "$PWD/rendering/src;$PWD/rendering/tests;$PWD/rendering/examples"
python -m pip install fast-simplification==0.2.0
python -B -m galaxea_r1.film --asset-dir artifacts/rendering/galaxea-r1-assets --cache-dir artifacts/rendering/galaxea-model-cache --output artifacts/rendering/my-r1-movie --samples grid2 --device-index 1 --validation
```

为拍摄命令加上 `--finish polished` 可生成亮面版，`--finish studio` 使用缎面版，默认值 `--finish urdf` 复现原版。每次拍摄指定新的输出目录。使用 `python -B -m galaxea_r1.compare_finishes --before <之前的完整输出目录> --after <新版完整输出目录> --output <新对照目录>` 生成同帧对照图并核对全部 240 帧。支持原配色与缎面、缎面与亮面两种比较。

加入 `--still 143` 可单独出双臂近景。使用 `--kinematics-only` 可在无 GPU 时导出完整轨迹和相机。运行 `python -m unittest galaxea_r1.test_model galaxea_r1.test_film` 可独立检查模型身份、关节变换、轮胎接地点的无滑移运动学，以及停车期间的双臂和夹爪行程。
