# 在摩尔线程 GPU 上运行 Phymeo 关节动力学与接触

`MuJoCoRuntime(..., mode="musa")` 使用 CPU MuJoCo 编译模型，然后由摩尔线程 GPU 执行 Phymeo 的 Tyx 内核。全移动关节模型可走恒质量路径。固定基座、由移动或转动关节构成的树可共同求解关节软限位、关节干摩擦和基本几何体的金字塔接触。基本接触支持 `condim=1`（法向）和 `condim=3`（增加两个切向）；平面、球与胶囊的受支持几何对还可使用 `condim=6`（再增加一个扭转、两个滚动分量）。没有接触几何对的模型也可直接求解关节约束。同批世界共用模型，各自保存初态、控制和接触状态。

单个自由根连接移动或转动关节时，MUSA 也可运行浮动基座的树动力学，并通过混合约束求解器传递足地反力。对应的模型范围与实测数据见[浮动基座与双足反作用](#浮动基座与双足反作用)。

## 运行

在装有 MUSA 驱动和 SDK 的 Linux 主机上使用 Python 3.11。编译器需要 `mcc`，运行时需要能够加载 `libmusa` 和 `libmusart`。以下命令从 Phymeo 仓库根目录执行，安装固定版 Tyx 需要该仓库的读取权限。

```bash
export MUSA_HOME="${MUSA_HOME:-/usr/local/musa}"
export PATH="$MUSA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$MUSA_HOME/lib:$MUSA_HOME/lib64:${LD_LIBRARY_PATH:-}"
python -m pip install -e '.[mujoco]' -r requirements/tyx-musa.txt 'pytest>=8,<10'
PHYMEO_TEST_MUSA=1 python -m pytest -v --require-tyx tests/mj_compat/test_mujoco_tyx_musa.py
PHYMEO_TEST_MUSA=1 python -m pytest -v --require-tyx tests/mj_compat/test_mujoco_tyx_musa_friction.py
PHYMEO_TEST_MUSA=1 python -m pytest -v --require-tyx \
  tests/mj_compat/test_mujoco_tyx_constraints.py::test_both_signed_sliding_directions -k musa
```

下面是可直接运行的最小模型。两个世界共用同一模型，控制和状态分别保存。

```python
from phymeo.backends.mujoco_runtime import MuJoCoControl, MuJoCoRuntime
from phymeo.builders.mujoco_compiler import compile_mujoco_xml

xml = """<mujoco>
  <option timestep="0.001" gravity="0 0 0"/>
  <worldbody><body name="mass"><joint name="slide" type="slide" axis="0 0 1"
    armature="0.04" damping="0.2"/>
    <geom name="ball" type="sphere" size=".1" mass=".5"/>
  </body></worldbody>
  <actuator><motor name="drive" joint="slide" gear="2"
    ctrllimited="true" ctrlrange="-5 5"/></actuator>
</mujoco>"""
model = compile_mujoco_xml(xml, require_asset=False)
with MuJoCoRuntime(model, mode="musa", world_keys=(4, 91)) as sim:
    sim.set_controls({4: MuJoCoControl([8.0]), 91: MuJoCoControl([-0.7])})
    for _ in range(24):
        sim.step(sim.timestep)
    for world, state in sim.snapshot().items():
        print(world, state.tick, state.q, state.v)
    print(sim.musa_device_report())
```

CPU 完成 MJCF 编译。Phymeo 复用现有 Tyx 动力学内核的中间表示，按设备报告的架构用 MCC 编译。GPU 保存当前状态和候选状态，成功读回并检查整批候选结果后才切换。控制目前从主机上传。要读取此次运动实际使用的接触力，取 `sim.integration_snapshot()[world].last_step.contacts`，其中 `wrench_contact_frame[0]` 是步首求出的法向力（N）。显式 `sim.snapshot()[world].contacts` 则会在 CPU 上按步末姿态重新计算接触。常驻训练通过 `sim.musa_resident()` 单独进入，张量互操作需安装匹配的 PyTorch 和 `torch_musa`。该入口与 Vulkan 渲染的设备选择各自独立。
