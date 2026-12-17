# 用 PhyMeo 运行耦合案例

先读 [spring_mass.py](spring_mass.py)，看两个求解器如何交换数据。想看电机怎么接到机器人，可以直接读 [robotr3.py](robotr3.py) 里的 `main()`。完整的传感器、控制器和电气模型回路在 [dualwheel.py](dualwheel.py)。

| 入口 | 用户定义的连接 | 一段内各自推进多少次 |
| --- | --- | --- |
| [弹簧与质量块](spring_mass.py) | 两个 `SolverExternal` 交换位移、速度和力 | 每 10 ms 各一次 |
| [RobotR3](robotr3.py) | 一个 MRDF 或 FMU、六个旋转端口、九个机械坐标 | 机械 2 ms 一次，电机 1 ms 两次 |
| [Bulldozer-4](bulldozer.py) | 四个独立世界，每个世界一个双缸模型和一套闭环机构 | 机械 400 µs 一次，液压 50 µs 八次 |
| [DualWheel W01](dualwheel.py) | 控制 MRDF → 十路占空比 → 电气 MRDF → 四根轴，母线电压返回控制器 | 控制和机械每 1 ms 各一次，电气 125 µs 八次 |

每个系统单独指定 `timestep`。选用 `SolverCoupled` 时，用户选定的 `method` 负责安排驱动和机械的推进顺序。基础的手动步进接口仍可独立使用，见[联合步进说明](../../docs/architecture/coupled-stepping.md)。

## 运行

从当前 PhyMeo 仓库根目录启动，使用已安装当前源码和 NumPy 的 Python 环境。弹簧案例无需模型文件。

```powershell
python examples/coupling/spring_mass.py --csv runs/spring.csv
```

其他三个入口还需要 MuJoCo（本次使用 3.3.7）和旧版案例目录。把 `$root` 指向同时包含 `test_data`、`artifacts` 和 `integrations` 的可信目录。以下 PowerShell 命令假定已将该路径写入环境变量 `PHYMEO_LEGACY_CASES`。MRDF 需要 [Windows x64、NVIDIA GPU 和本机运行库](../../docs/architecture/mrdf.md)。旧目录中的 Python 代码和二进制库会在本机执行。

```powershell
$root = $env:PHYMEO_LEGACY_CASES
python examples/coupling/robotr3.py $root --drive mrdf --steps 928 --csv runs/r3-mrdf.csv
python examples/coupling/robotr3.py $root --drive fmu  --steps 928 --csv runs/r3-fmu.csv
python examples/coupling/bulldozer.py $root --method closure4 --steps 1400 --csv runs/closure4.csv
python examples/coupling/bulldozer.py $root --method mean --steps 1400 --csv runs/mean.csv
python examples/coupling/bulldozer.py $root --method dmdc --steps 32 --csv runs/dmdc.csv
python examples/coupling/bulldozer.py $root --method zoh --steps 32 --csv runs/zoh.csv
python examples/coupling/dualwheel.py $root --steps 250 --csv runs/w01.csv
```

`--steps` 以通信段计。`--csv` 可省略。弹簧包含初值行，其他示例每次成功提交后写一行，推土机每个世界各写一行。`time_s` 为机械段末时刻，`drive_s` 为驱动器段末时刻。

## 一个执行器怎么接四根轴

[双轮车](dualwheel.py)的 `law` 和 `electrical` 分别打开 `WheelRouteControl.mrdf` 和 `DualWheelRobot_Electrical_RotorElectrical_test.mrdf`。两份模型和原车 `robot.xml` 放在 `artifacts/dualwheel-1/phyzoic-gui/wheel-current/DualWheel-W01/Case/models`。`SHAFTS` 把左右车轮及左右髋部电机轴映射到文件中的关节名。

```python
drive = builder.add_actuator(
    controller=route_controller(law),
    model=four_motors(electrical),
    transmissions={axis: ac.Direct(joints[name]) for axis, name in SHAFTS.items()},
    timestep=0.000125,
)
model = builder.finalize()
state, out, control = model.state(), model.state(), model.control()
```

控制器测量减速后的髋关节、电机模型读取高速转子。模型文件把速度分量也标为 `rad`，脚本显式指定 `rad/s`，加载时会提示单位覆盖。`ReleasedRoute` 只在零时刻发布原车的六路 0.5 与四路 0，第一次控制计算在 1 ms。`controller_s`、接触力和占空比属于段初采样，电流和电磁力矩属于段末。首段母线输入采用 7.3 V，后续使用电气模型实算值。

```python
method = coupling.Jacobi(motion_predictor=predictor)
solver = SolverCoupled(mechanics.bind(model), [drive], method=method)
for _ in range(args.steps):
    control.set_actuator(drive, **sensors(robot, origin))
    result = solver.step(state, out, control)
    accepted(result)
    state, out = out, state
    motor_torque = state.actuator(drive).ports["left_wheel"].effort
    applied_torque = state.drive_effort[0]
```

左轮直接传动时，`left_wheel_Nm` 记录本段刚算出的电磁力矩，`left_wheel_applied_Nm` 记录本段机械使用的力矩。Jacobi 锁定段初载荷，第二行的施加力矩应等于第一行的电磁力矩。

## 六轴机器人更换驱动文件

[RobotR3](robotr3.py) 读取 `test_data/20261123ForWangH/RobotR3-32` 的 XML、减速比和角度零点。前三轴连接独立转子，后三轴通过带符号的减速比连接法兰。`axis1_rad` 是法兰绝对角度，`axis1_Nm` 和 `axis1_applied_Nm` 都折算到电机轴侧。

- `--drive mrdf` 读取 `RobotR3_CoupleTest_FullRobotTest3_1.mrdf`。每段额外提供六轴法兰角度、速度、加速度，两次电机子步之间保持这些量。
- `--drive fmu` 读取 `artifacts/p2pe/robotr3-drive/RobotR3_Split_Drive.fmu`。[适配器](_r3_fmu.py) 调用旧目录 `integrations/phycore/robotr3/drive.py` 中的 FMI 2.0 Model Exchange 积分器，并读取 `RobotR3SixAxisSplit/verification/results.json` 中的初始预载。它只针对这份 FMU。

## 双缸液压怎样换算法

[推土机](bulldozer.py) 把机械行程 `s` 映射到液压输入 `0.15 - s`。传动的雅可比为 −1，原始液压力反向后为机械伸出力。CSV 中 `pitch` 表示俯仰，`lift` 表示举升。`*_end_N` 是液压末值，`*_applied_N` 是本段机械施力，`*_mean_N` 是八个子步右端力的实测均值，单位均为 N。

| `--method` | 液压如何接收运动 | 机械如何接收力 |
| --- | --- | --- |
| `zoh` | 保持段初行程和速度 | 保持段初力 |
| `dmdc` | 保持 DMDc 预测的段末行程和速度 | 保持段初力 |
| `mean` | 线性外推终点，Hermite 插值 | 液压先算完，机械使用本段实测均力 |
| `closure4` | DMDc 预测终点，线性插值 | 前 21 段保持段初力，第 22 段起使用预测均力 |

默认 `--hydraulics interval` 读取 `test_data/Bulldozer-4-MeanForce` 的 14 输入模型 `BulldozerHydIntervalMacro.mrdf`，在每个液压子步提供中点和右端运动。四种方法可以使用同一份文件。`models/commands.f32` 按举升、俯仰排列，每段取首行。要观察非零手柄指令，请使用至少 1252 段。

旧六输入模型使用独立目录 `test_data/Bulldozer-4`，需要 `vendor/modelica/BulldozerHydMacro.mrdf`、`models/mechanical/MechanicalPassive.xml` 和 `models/commands.f32`。该包未包含在本次提供的文件中。以下命令供持有该包时使用，缺文件会报错。

```powershell
python examples/coupling/bulldozer.py $root --hydraulics original --method dmdc
```

## 案例代码的边界

- [机械适配器](_mechanics.py) 让 MuJoCo CPU 直接积分原 XML 的全部自由度、接触和约束。临时 URDF 仅在 PhyMeo 注册交换坐标。`sim.FramePublisher` 发布状态，`sim.HostFrame` 携带坐标和施力。该适配器用于顺序推进，未实现反复试算、重置或回退。
- [逐轴 DMDc](_prediction.py) 和[阀闭度均力预测](_hydraulics.py) 使用 NumPy 双精度最小二乘，训练只在段接受后更新。它们展示用户算法的接入方式。旧版 CUDA 的精度、接触求解和执行顺序可能导致轨迹差异。
- [测试](../../tests/sim_v1/test_coupling_examples.py) 校验交换时序、传动符号、时钟、控制初值和预测开始时刻。`python -m pytest tests/sim_v1/test_coupling_examples.py -q` 默认执行不依赖外部文件的测试。设置 `PHYMEO_LEGACY_CASES` 会启用真实模型测试。六输入版通过测试替身核对端口，尚未用原包做数值验证。
