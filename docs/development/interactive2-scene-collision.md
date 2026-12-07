# 从冻结场景查询碰撞

在 builder 上用 `add_pair(..., mode="external")` 登记需要公共查询的配对。HOST 入口接收冻结的刚体 Model，可查询球、盒和固定平面。它取用 State 中每个实例的姿态，复合形状的局部位姿也参与变换。多个世界使用同一个 CompactWorldContactWorkspace，各自报告容量和证据。

```python
from phymeo import sim

with sim.CollisionPipeline(model, limits=sim.ContactBufferLimits(contacts=64)) as pipe:
    out = pipe.contacts()
    report = pipe.collide(a, out)
    if out.valid:
        for pair in out.rows:
            print(pair.first, pair.second, pair.status, pair.witness)
```

当前帧的离散查询在单一时刻取样。显式扫掠使用 `CollisionPipeline(model, mode="sweep")`，调用 `pipe.collide(a, out, motion=sim.TranslationSweep(duration_s, displacements))`。位移为世界坐标的米数，字典完整覆盖 `pipe.keys`，固定物体须显式给零。管线从当前帧计算起点。结果保留首碰的归一化时间包围区间，可用 `report.intervals` 换算成仿真时刻。此版本支持显式平移，具体形状配对以底层检测证据为准。遇到未解析的特征，返回 `unresolved` 和原始诊断。

物理预测有独立入口。它在同一个刚体求解器的自由运动候选上取样，使用其校验过的法向、接触点和稳定位置。

```python
with sim.RigidHostSolver(model) as solver, sim.CollisionPipeline(model) as pipe:
    out = pipe.contacts()
    report = pipe.predict(a, out, solver=solver, control=control, dt=h)
    if out.valid:
        receipt = solver.step(a, b, control, dt=h, contacts=out)
```

这条响应路径支持球心在质心的自由球与固定水平平面，使用零摩擦、零恢复系数。预测包绑定求解实例、世界、generation、epoch、tick、时间区间及状态和控制输入，只能使用一次。结果状态为 `capacity_exceeded` 时，通过 `required_contacts` 和 `overflow` 可查需求。候选容量先耗尽时，接触数仍未知。调用失败会使传入的输出失效；扩大容量后重新查询。离散和扫掠报告可保留作几何观察。力在求解器成功发布后读取。
