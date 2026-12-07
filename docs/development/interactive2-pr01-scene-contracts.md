# PR01 场景身份、状态与提交

本批交付台账 01-A、01-B，对应 V04、V05。入口为 `from phymeo import sim`。范围是 CPU/FP64 关节数据与单世界同步发布规则。模型可以描述多个世界；逐世界进度可以表示部分完成。能够编译和推进哪些实际场景，由后续求解器适配器验收。

## 如何使用当前接口

下面用已有的 URDF 加载器演示构建器未来要生成的数据。示例在仓库根目录运行。该资产只用内嵌几何，网格文件依赖为空。Q 是位置坐标数，V 是速度坐标数，D 是驱动通道数。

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

## 复验与后续接入

2026-12-07 在 Windows、Python 3.11.15、NumPy 2.4.6 上运行本批 214 项测试，全部通过。上面的公开接口示例也使用本分支源码和实际 URDF 单独运行通过。Ruff 检查与格式检查覆盖本批 9 个 Python 文件。

在仓库根目录设置 `PYTHONPATH=src` 后运行 `python -m pytest -q tests/sim_v1 --ignore=tests/sim_v1/pr00`。V04 覆盖外部世界键、作用域和独立 Q/V/D 布局；V05 覆盖复制、控制保持、跨实例、重置和拒步。发布用例向接口提供可控的后端读回，真实 HOST 物理轨迹参见 [PR00](interactive2-pr00-host-baseline.md)。

- [模型与真实 URDF 的冻结测试](../../tests/sim_v1/test_model_identity.py)
- [独立控制字段与关节限位测试](../../tests/sim_v1/test_control.py)
- [控制与单世界发布测试](../../tests/sim_v1/test_state_publication.py)
- [逐世界回执与部分进度测试](../../tests/sim_v1/test_step_receipt.py)

PR02 将上面的显式登记过程封装成 `ModelBuilder.add_urdf()`、初态与驱动设置和 `finalize()`。PR03 再让真实 HOST 适配器在一次调用中提交控制、推进后端并读回关节状态，与 PR00 的逐帧记录比较。
