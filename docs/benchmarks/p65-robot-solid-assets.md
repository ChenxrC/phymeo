# 机器人资产的圆柱、胶囊与椭球

本地 URDF 可将 `<cylinder radius="r" length="L"/>` 导入为标准 Z 轴圆柱，半径为 r，半高为 L/2。本地 MJCF 的 cylinder、capsule 使用 `size="r h"`，h 为圆柱型轴段的半长。包含球帽的胶囊最大全长为 2(h+r)。ellipsoid 的三个 size 是局部 X/Y/Z 三个半轴。碰撞中心、安装坐标与本体惯性分别保留。两个导入入口仍返回同一 RobotAsset。[URDF 入口](../../src/phymeo/builders/urdf.py) · [MJCF 入口](../../src/phymeo/builders/mjcf.py)

```python
import numpy as np
import phymeo as ph

asset = ph.load_mjcf("tests/reference_newton/robot/solid_arm.mjcf.xml")
paths = asset.collision_motion(np.array([np.pi / 2]))
with ph.CollisionWorkspace(asset.collision_model) as workspace:
    pairs = ph.detect(asset.collision_model, paths, ph.CollisionPolicy(margin=0.1), workspace)
```

## 局部几何与实际关节坐标

圆柱和椭球在注册时保存材料中心、主尺寸及相对本体的安装旋转。调用 `collision_motion(q)` 后，中心来自实际 FK，`body_orientation_xyzw` 给出该本体到世界的初始旋转。碰撞查询将本体旋转与局部安装各用一次。胶囊沿轴取两个球心，由现有圆形碰撞通路使用这两个材料点及实际半径。[共享资产注册](../../src/phymeo/builders/_robot_asset.py) · [曲面坐标约定](../../src/phymeo/constraints/curved_solids.py)

对于 MJCF 圆柱和胶囊，`fromto="x1 y1 z1 x2 y2 z2"` 在本体局部坐标定义两端和中点。端点间距的一半覆盖第二个尺寸（若显式给出），第一个尺寸仍决定半径。胶囊的这两个端点为球帽球心。圆柱的这两个端点为端盖中心。定向的 +Z 按实际 MuJoCo 编译器与 Newton 1.7 导入源码选取“第二点指向第一点”。MuJoCo XML 网页对此方向的概述相反，两个轴对称实体的占据体和无序端点一致。实现对平行、反平行、近反平行和斜向的有效轴分别校验，并具名拒绝零长轴段、错误尺寸个数和不受支持的 `fromto` 与显式位姿组合。[MuJoCo XML 说明](https://mujoco.readthedocs.io/en/stable/XMLreference.html#body-geom) · [MuJoCo 编译实现](https://github.com/google-deepmind/mujoco/blob/main/src/user/user_objects.cc) · [Newton 1.7 MJCF 导入器](https://github.com/newton-physics/newton/blob/v1.7.0/newton/_src/utils/import_mjcf.py)
