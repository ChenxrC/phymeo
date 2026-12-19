# 场景身份、状态与提交

## 如何使用当前接口

示例在仓库根目录运行。该资产只用内嵌几何，网格文件依赖为空。Q 是位置坐标数，V 是速度坐标数，D 是驱动通道数。

```python
from hashlib import sha256
from pathlib import Path

from phymeo import load_urdf, sim

path = Path("tests/reference_newton/robot/arm.urdf")
source = path.read_bytes()
asset = load_urdf(path, source=source)
record = sim.AssetRecord(
    asset, path.as_posix(), sha256(source).hexdigest(),
    nq=2, nv=2, drive_q_indices=(0, 1), drive_v_indices=(0, 1),
    names={"joint": asset.joint_names},
)
builder = sim.BuilderIdentity()
arm = sim.AssetHandle(builder, world=17, index=0, name="arm")
instance = sim.ModelInstance(arm, record, q=[0, 0], qd=[0, 0],
                             kp=[10, 10], kd=[1, 1], effort_limit=[12, 8])
model = sim.Model(builder, world_keys=(17,), instances=(instance,))
a, out, control = model.state(), model.state(), model.control()
control.set_joint_targets(arm, q=[0, 0], feedforward=[0.1, 0.2])
control.set_joint_targets(arm, q=[0.01, 0])  # 保留两个驱动先前的前馈
assert model.world_slot(17) == 0
assert control.freeze().feedforward.tolist() == [0.1, 0.2]
```

模型的物理内容指纹可供对照，独立冻结的两个模型各有自己的模型身份。句柄由构建器、世界和登记实例共同确定。输入数组、调用方之后编辑的命令、另一个运行实例恰巧相同的帧号，均不能改变已确认的物理状态。

## 运行时如何判定一帧

| 情况 | 调用方可依赖的结果 |
| --- | --- |
| 已确认完整一步 | `accepted[slot]` 为真。输出缓冲成为该实例下一步的有效输入，旧输入可回收作输出。 |
| 后端能证明已拒绝 | 最后确认帧继续有效，输出缓冲保留原内容，可按回执决定是否重试。 |
| 后端进度未知或读回与预期时间、步号、精度不符 | 返回 `UNKNOWN`，未知世界的 `advanced_dt` 为 `None`。单世界发布器停止接收步进，直到后端重置且初态读回成功。 |
| 多世界部分完成，或一个世界只完成部分子步 | 回执分别标记完整帧、子步、未尝试和未知。只有已确认的完整帧可发布。此处验收的是回执表达能力。 |

`snapshot()` 返回调用方独立持有的数组。`copy_from()` 复制数值和来源，不转移推进资格。状态戳包含运行实例、世界键、重置代次、提交版本和步号。输入输出混用、外来句柄、跨模型状态、重置前的旧输入或输出都会在调用后端之前被拒绝。控制按模型持有，可跨该模型的运行实例复用；每次尝试捕获一个不可变控制包。
