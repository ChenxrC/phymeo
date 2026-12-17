# Newton 电机驱动迁移到 PhyMeo / TYX

2026-12-15 在 NVIDIA GeForce RTX 5060 Laptop GPU 上验证。选取 Newton 1.9.0 的显式驱动链。在同一单轴惯量、同一输入下，三组闭环各运行 1,000 步。TYX CUDA 相对 Newton/Warp 的最大关节角绝对差为 **1.715 × 10⁻⁷ rad**，最大关节力矩绝对差为 **3.607 × 10⁻⁶ N·m**。

![直流电机响应、绕组电流及三组模型的关节角误差](rotor.png)

前两幅图显示直流电机配 PID 的响应。第三幅图比较三种驱动的角度差，纵轴单位为纳弧度。这里的误差是两套仿真结果之间的差异，控制目标的跟踪偏差见第一幅图。

## 接到关节上

以下代码在 PhyMeo 环境运行，使用 TYX 的 CUDA 设备。CPU 对照使用 `ac.NativeTYX("cpu")`，计算路径为 CPU C++。示例中的 `builder` 和 `joint` 分别来自 `sim.ModelBuilder` 和 `builder.lookup(arm, "joint", "yaw")`。

```python
from phymeo import actuation as ac, sim

servo = ac.Actuator(
    sensor=ac.Encoder(),
    controller=ac.PID(kp=1.0, ki=0.4, kd=0.042,
                      integral_max=0.035, output_space="duty"),
    model=ac.DCMotor(kt=0.2, resistance=2.0, supply_voltage=24.0),
    transmission=ac.FixedGear(ratio=3.0),
    limits=ac.CurrentDutyLimit(max_current=4.0, max_duty=0.85),
    backend=ac.NativeTYX("cuda:0"),
)
motor = builder.add_actuator(joint=joint, actuator=servo, name="yaw_motor")
model = builder.finalize()
a, out, control = model.state(), model.state(), model.control()
control.set_actuator(motor, q=3.0 * 0.35)

with sim.solvers.SolverArticulation(model) as solver:
    motor.step(a, out, control, dt=0.001)
    receipt = solver.step(a, out, control, dt=0.001)
    if receipt.status is sim.StepStatus.ACCEPTED:
        sample = out.actuator(motor)
        print(sample.electrical, sample.effort, out.drive_effort)
```

目标位置和速度在电机侧。省略控制器可以用 `control.set_actuator(motor, duty=0.4)` 直接给定有符号占空比。这个输入在 Newton 的显式路径中等价于零增益 PD 的前馈项。理想驱动则使用 `ac.IdealMotor()` 搭配 `output_space="effort"`，可叠加 `ac.EffortSpeedLimit(1.2, 12.0, 0.8)` 与 `ac.EffortLimit(0.65)`。

## 组件归属

| 位置 | 责任和验证范围 |
| --- | --- |
| [controllers](../../../src/phymeo/actuation/controllers) | PD、PID、偏置和前馈。PID 用步首误差更新积分并按 `integral_max` 限幅，候选积分随机械状态提交。 |
| [models/dc_motor.py](../../../src/phymeo/actuation/models/dc_motor.py) | 声明绕组电阻、转矩常数、直流供电电压。电机为准静态平均电压模型，绕组电流没有独立积分状态。 |
| [limits/motor.py](../../../src/phymeo/actuation/limits/motor.py) | `CurrentDutyLimit` 先用实际轴速、反电动势和电流窗口限制占空比，再限制占空比幅值。理想驱动的 `EffortSpeedLimit` 限制力矩转速包络。两种方式分别适用，避免重复施加反电动势效应。 |
| [NativeTYX](../../../src/phymeo/actuation/backends/native_tyx.py) 和 [批量适配器](../../../src/phymeo/actuation/backends/_tyx_batch.py) | 按模型、控制器、设备和限制类型分组。组内每个槽可有独立参数。每线程复用一组临时数组，重试时从已确认帧重新装载 PID 积分。 |
| [Actuator.step 的执行计划](../../../src/phymeo/actuation/system.py) | 传感器读数用于反馈，真实速度用于电机和速度包络。沿用 PhyMeo 传动与雅可比回投，按显式步进顺序累加关节力矩，保留关节侧总限幅。 |
| [原始算法与清单](../../../src/phymeo/actuation/backends/_newton/SOURCE.json) | 从 Newton 1.9.0 的 `newton/_src` 取 12 个原文件，保留物理内核、类、参数和 launch 调用。仅把 Warp 导入替换为 [TYX 入口](../../../src/phymeo/backends/_actuation_tyx.py)。许可证随包提供。 |

该版本的关键控制链是 `PID → 占空比限制 → 电压 → MotorDC → 传动 → 关节`。直流电机端电压为实际占空比乘母线电压。绕组电流满足 `I = (U − kt·ω) / R`，电机侧力矩为 `kt·I`。回读的绕组电流由电机力矩除以 `kt` 得到。母线电流和等效电导由 Newton 内核输出，分别为 `d·I` 和 `d²/R`。占空比与电流约束可能在高速时冲突，不能把电流窗口当作所有转速下的硬保证。

## 闭环结果

两侧均为无重力、无接触、转动惯量 0.02 kg·m² 的单轴转子。Newton 侧用 `SolverFeatherstone` 和原版 `actuator.step`，PhyMeo 侧用 `SolverArticulation` 的 HOST 路径。机械积分分别独立执行。时间步长 1 ms，关节目标从 0.35 rad 在 350 ms 切换到 −0.20 rad，在 700 ms 回到 0。另有小幅动态速度目标和前馈。每步都记录关节角、角速度、力矩、积分、端电压和绕组电流。

| 驱动 | TYX 执行设备 | 最大角度差 rad | 最大角速度差 rad/s | 最大关节力矩差 N·m | 最大绕组电流差 A |
| --- | --- | ---: | ---: | ---: | ---: |
| 直流电机 + PID | CUDA | 1.715e-7 | 3.906e-6 | 3.606e-6 | 6.010e-6 |
| 直流电机 + PD | CUDA | 6.523e-8 | 2.009e-6 | 2.503e-6 | 4.172e-6 |
| 理想驱动 + PID + 力矩转速限制 | CUDA | 1.419e-7 | 1.743e-6 | 1.073e-6 | — |
| 直流电机 + PID | CPU C++ | 1.716e-7 | 3.897e-6 | 3.695e-6 | 6.159e-6 |
| 直流电机 + PD | CPU C++ | 6.495e-8 | 2.026e-6 | 2.593e-6 | 4.321e-6 |
| 理想驱动 + PID + 力矩转速限制 | CPU C++ | 1.425e-7 | 1.755e-6 | 1.073e-6 | — |

对于 CUDA 的直流电机 PID 组，第一步端电压为 8 V，绕组电流约 4 A，电机力矩约 0.8 N·m，经 3 倍传动产生约 2.4 N·m 的关节力矩。350 ms 时关节角为 0.35520 rad，700 ms 时为 −0.20515 rad，1 s 时为 −0.000200 rad。1,000 个采样中有 95 次绕组电流绝对值超过 3.99999 A，有 51 次端电压与绕组电流的乘积为负，表明有瞬时能量回流。未模拟电池荷电状态。

## 复现

使用两个隔离的 Python 环境。参考环境装有 `newton==1.9.0` 和 `warp-lang==1.19.0`。候选环境使用当前 PhyMeo 源码与 TYX 0.2.0a2，实测 TYX 集成源码提交为 `7d7106f`。脚本在候选进程中阻止导入 Newton 和 Warp。以下 PowerShell 命令中的 `$ref` 与 `$candidate` 为两个解释器路径，工作目录为 PhyMeo 仓库。

```powershell
$run = "scripts/compare_newton_actuation.py"
$out = "reports/newton-actuation"
& $ref $run newton --out $out --device cuda:0
& $candidate $run tyx --out $out --device cuda:0
& $candidate $run compare --out $out --device cuda:0
& $candidate $run tyx --out $out --device cpu
& $candidate $run compare --out $out --device cpu
& $candidate -m pytest -q tests/sim_v1/test_newton_actuation.py --require-tyx
```

[对照脚本](../../../scripts/compare_newton_actuation.py) 输出原始轨迹 CSV 并按列检查阈值。[迁移测试](../../../tests/sim_v1/test_newton_actuation.py) 的 8 项检查包括源文件还原哈希、信号类型、批量异参、反向传动、再生电流、超速制动、机械拒步重试、积分饱和和部分世界提交。

## 迁移约定与剩余边界

- 现有 `newton-tyx` 工作树对应 1.2.0rc3。其 `tools/check_backend_contract.py` 检查 597 个文件，其中 112 个登记为后端导入变更，无失败。1.9.0 的 12 个文件另以独立 SHA-256 清单验证，按 LF 归一化并还原导入后与本机安装源逐文件一致。
- TYX 集成树的公共数组测试 29 项通过。候选复用公共数组、CUDA 与 CPU C++，未引入独立数组、编译器或运行时，未重写电机内核。替换执行后端时只通过一个项目适配入口导入 `tyx.compat.warp`。
- 电机和控制器按 FP32 计算。传感、传动投影、状态发布仍在同步 HOST 路径，每步涉及读回。未验证端到端速度提升、常驻 GPU 图、AOT、HIP、反向传播、隐式驱动、电感、热模型或共享电源。CPU LLVM 探测遇到原内核的 uint32 数组索引限制，CPU 路径明确选择 C++。
- 基础回归 773 项通过，60 项跳过。使用已装 TYX 轮包的非 CUDA 框架及迁移测试 20 项通过。仓库导入检查仍报告 `sim/_av_mpm.py` 与 `sim/_av_particle_boundaries.py` 原有的 4 处导入，本次执行器路径无违规。
