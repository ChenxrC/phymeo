# 从物理状态读取深度、法线和形状编号

`ph.DepthCamera(width, height, vertical_fov_rad)` 从给定的碰撞模型和当前几何位置返回四张图。每个像素同时给出沿视线的距离、沿相机前向的距离（单位 m）、世界系法线和碰撞形状索引。用 `image.keys[i]` 取回世界、物体和形状编号。相机向局部 −Z 看，+Y 向上，像素从左上角计。未命中返回无穷远、零法线和 −1。相机可指定世界、姿态与近远截面。

```python
camera = ph.DepthCamera(160, 120, vertical_fov_rad=1.0)
poses = asset.collision_motion(accepted_robot_state.q)
image = camera.capture(asset.collision_model, poses, position_m=eye, orientation_xyzw=view_xyzw)
```

对等距离命中，按注册时的稳定编号选择。深度和几何法线由[传感器](../../src/phymeo/sensors/depth_camera.py)计算。需要跨世界的批量 TYX 观测时可用[射线查询](p65-device-raycast.md)。
