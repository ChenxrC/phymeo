# 构建接触场景并读取力和几何快照

`ContactSceneBuilder` 接受按世界编号、局部物体编号登记的有限箱、一般凸工具和三角材料片。箱的半尺寸以米计，给出质量后可直接采用均匀箱主惯量。一般凸工具需给出主惯量和相对质心的本地顶点。每个片节点有独立质量和速度，共用节点只登记一次，每条材料边至多建一个 XPBD 距离约束。两类场景均用 `build()`、`sample()` 和 `step(dt, external)`，从同一返回对象读取入口材料力、接受后的节点/刚体状态和真实扫掠诊断。[公共接口](../../src/phymeo/runtime/contact_scene.py) · [两套物体声明与共同推进循环](../../examples/declared_contact_scene.py)

## 运行两个示例

从仓库根目录运行。第一个示例在两个世界中堆放箱体，并只对其中一组的顶箱施力。第二个示例让四面体工具按压两片共边的三角面，同时输出深度。

```powershell
python examples/declared_contact_scene.py --case stack --backend host --output stack.json
python examples/declared_contact_scene.py --case tool-sheet --backend host --depth --output tool-sheet.json
```

安装相应的 TYX 后端后可改用 `--backend interpret` 或 `--backend cuda`。材料站点映射、部分窄相和路径检查仍在主机执行。深度图由主机相机采集。

## 球、椭球与有限凸体

同一构建器也接受 `add_sphere(body, radius, mass=...)` 和 `add_ellipsoid(body, semi_axes, mass=...)`，尺寸单位为米，质量单位为 kg。球和椭球按均匀实心体计算主惯量。椭球半轴随物体的真实四元数转动。球心位于凸体外时，静态查询从实际凸面、棱或顶点投影，保留原材料地址。加载阶段和整步防穿过检查采用同一对登记形状。[源代码](../../src/phymeo/runtime/contact_scene.py) · [面、棱、角、交换材料顺序和全场转动](../../tests/contact_laws/test_contact_scene_round_bodies.py)

## 接受状态的光学快照

`scene.geometry()` 返回 `time_s`、`model` 和按完整 `CollisionKey` 索引的静态 `poses`。刚体本地材料顶点随当前质心和实际旋转变换，三角面从共享粒子行读取各自三个当前节点。姿态数组由独立只读存储支撑。后续物理步、修改外部状态副本或关闭运行时之后，先前快照仍可用于同一次曝光。示例中的 `--depth` 在初态和每一接受物理时刻使用真实 HOST 相机。[公开例程](../../examples/declared_contact_scene.py) · [快照与光学专项](../../tests/contact_laws/test_contact_geometry_snapshot.py)

```python
reading, exposure = scene.observe_scene()
image = camera.capture(exposure.model, exposure.poses, world=7)
```

`observe_scene()` 在同一把锁内读取当前的材料力和几何。若要检查本步积分实际施加的力，读取 `last_frame.loads`。它记录步首的力，可能与步末重新采样得到的力不同。

## 失败与重试

每个同世界形状对必须显式分配材料或排除，共边等实际拓扑信息保留在碰撞模型中。本例将片自身两面的互作用显式排除。漏配、未支持的布–布摩擦法则，以及在 FP32 中退化的正逆质量或三角面均会报错。候选容量不足、两个端点分离但步内穿过实体的外力输入都会保留之前的已接受态与物理帧，同一实例随后可继续。每次 `build()` 都拥有独立状态和资源，原构建器可以继续添加物体。关闭后可从同一声明另建新实例。

另见[一个 URDF 与多个自由体](p65-robot-multiobject-scene.md)和[测量接触力矩](p65-contact-wrench.md)。
