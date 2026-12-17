# 用 MRDF 驱动关节

`actuation.MRDF(path)` 可直接用于 `ExternalModel` 和 `ExternalController`。原生执行支持 Windows x64、NVIDIA GPU、MWS Real 标量和展平的一维向量。单独查看端口信息无需安装原生库。只加载可信模型，归档中的 DLL 会在当前 Python 进程内执行。

完整的热、电、流体或其他独立系统可以直接使用 [`backends.MRDF` 与 `SolverExternal`](solver-exchange.md)，无需注册驱动或指定机械端口。`actuation.MRDF` 和 `backends.MRDF` 指向同一个类。

## 使用方式

下面假设 `Motor.mrdf` 的输入为电压 `V` 和轴速 `w`，输出为力矩 `T`。`builder` 和 `joint` 来自已经导入的机械模型。实际变量名由文件决定。

```python
from phymeo import actuation, sim

with actuation.MRDF("Motor.mrdf", precision="float32") as backend:
    motor = actuation.ExternalModel(
        type_id="electrical.motor",
        backend=backend,
        mechanical_port=actuation.RotationalPort(),
        inputs={
            "voltage": actuation.InputPort("V"),
            "velocity": actuation.InputPort("w"),
        },
        outputs={"torque": actuation.OutputPort("T")},
    )
    drive = builder.add_actuator(joint=joint, model=motor, timestep=0.000125)
    model = builder.finalize()
    state, out, control = model.state(), model.state(), model.control()
    control.set_actuator(drive, voltage=24.0)

    with sim.solvers.SolverArticulation(model, timestep=0.001) as solver:
        for step in range(3):
            for substep in range(8):
                drive.step(state, out, control)
            result = solver.step(state, out, control)
            if result.status is not sim.StepStatus.ACCEPTED:
                raise RuntimeError(result.reason)
            state, out = out, state
            print(state.actuator(drive).effort)
```

- 先读取 `backend.port_metadata()` 可查看变量名和文件标注的单位。所有 Real 输入都必须绑定，可只声明所需输出。向量分组与单位换算见[端口规则](actuator-models.md#信号单位与形状)。
- `precision` 描述模型 DLL 中 `MwsReal` 的二进制类型。运行时在文件同目录的 `include/mws_common_decl.h` 和上一级的 `sdk/include/mws/mws_common_decl.h` 中查找类型声明。能读到匹配声明时可省略。单独分发的文件请向导出方确认，`float` 填 `"float32"`，`double` 填 `"float64"`。两种 DLL 导出函数同名，错误的精度可能导致原生进程崩溃。无法判断时在执行前报错。
- `solver_method` 默认 `"ImplicitEuler"`，`tolerance` 默认 `1e-4`。按模型导出要求设置。步长取驱动或控制器自身的步长，首次调用时写入 MWS。每条轨迹内固定。机械求解器有自己的步长。
- `with` 或 `backend.close()` 释放这份配置下的所有原生实例。同一份 `MRDF` 配置可以给多个独立设备使用。请让使用这份配置的所有设备共用该资源生命周期。手动指定 `adapter=` 时，原有适配器负责资源管理。
- [四轴电驱示例](../../examples/newton_style/mrdf_actuator.py)把真实电驱连到[四个独立测试转子](../../examples/newton_style/four_rotors.urdf)。[控制器与电驱联合测试](../../tests/sim_v1/test_mrdf_native.py)展示两份不同周期的 MRDF 如何交换占空比和母线电压。两者都只检查接口和时序，未建模整车平衡或地面接触。

## 一次性构建

准备 Visual Studio 2022 C++ x64 工具链、Windows SDK、CMake 3.20 或更新版本、NVIDIA 驱动、可使用的 Phyzoic GPU Solver C++ SDK 和 Python 环境。在仓库根目录执行，替换下列示例路径。双精度需要导出方的 FP64 头文件目录。只使用单精度时省略 `-DMWS_DOUBLE_INCLUDE` 选项。

```powershell
$phyzoic = "D:/SDK/Phyzoic-GPU-Solver-Cpp-20261215"
$doubleHeaders = "D:/Cases/RobotR3-32/vendor/modelica/include"
cmake -S native/mrdf -B build/mrdf -G "Visual Studio 17 2022" -A x64 `
    "-DPHYZOIC_ROOT=$phyzoic" "-DMWS_DOUBLE_INCLUDE=$doubleHeaders" `
    "-DCMAKE_INSTALL_PREFIX=$env:LOCALAPPDATA/PhyMeo/mrdf/v1"
cmake --build build/mrdf --config Release
cmake --install build/mrdf --config Release --component runtime

python examples/newton_style/mrdf_actuator.py "D:/Cases/DualWheelRobot_Electrical_RotorElectrical_test.mrdf"
```

[构建配置](../../native/mrdf/CMakeLists.txt)引用外部 SDK 的 `sdk/adapter/PeMrdfVendorDll.cpp` 和相关头文件。FP64 目标使用构建目录内的副本，按双精度结构体重新检查字段偏移。源 SDK 保持原样。未随仓库分发供应商 SDK、模型或已编译库。单独部署时也可将 `PHYMEO_MRDF_LIBRARY`、`PHYMEO_MRDF64_LIBRARY` 分别指向两个桥接 DLL 的绝对路径。

## 状态和失败处理

`SolverPhyCore` 已支持在标量关节上用 [`FixedPoint` 对同一通信区间反复试算](coupled-stepping.md#solverphycore-与-mrdf-驱动)。机械侧保留候选状态，MRDF 侧从已接受的驱动记忆恢复输入历史。多轮迭代可能触发多次重放，实际耗时取决于历史长度和模型。

`MRDF` 读取 XML 并保存归档摘要。`finalize()` 检查端口、引用号和部署条件。[运行时](../../src/phymeo/backends/mrdf_runtime.py)在首次步进时校验归档摘要，将 DLL 和资源解到私有目录。[C++ 桥接库](../../native/mrdf/bridge.cpp)负责初始化模型、在复位前提供首帧输入、按引用号写入输入、调用 `MwsDoStep` 和读回观测。

[内置适配器](../../src/phymeo/backends/external/_mrdf.py)要求相同初值和输入能够重复产生相同的输出。连续推进复用实例。驱动和控制器各自的帧保存不可变输入历史，历史前缀由多个帧共享。回到旧帧时，适配器重建原生实例，重放到该帧，并逐步核对输入和全部 Real 输出的摘要。若输出不一致、模型要求复位或原生步进失败，丢弃实例并报错。重放依赖模型自身的确定性，无法恢复外部文件写入等副作用。

| 能力 | 内置实现 |
| --- | --- |
| `substepping`、`reset` | 支持连续固定步长推进和从初始帧重新开始 |
| `trial_step`、`rollback` | 可丢弃候选帧并根据输入历史重试 |
| `checkpoint`、`restore` | 无原生检查点和任意时刻的直接恢复 |
| `variable_dt`、`directional_derivative`、`jacobian` | 未启用 |

每次从初始帧开始推进都会建立一条独立轨迹。两个注册项、不同世界、同一模型的两次独立运行可共用一份配置。多端口模型每次只调用一次引擎。同一轨迹从旧帧分叉时需要重放。最后一个持有轨迹的帧释放后，对应缓存可以回收。历史占用随输入数和步数线性增长，回到第 N 步需重放 N 次。本实现通过主机传递数据，未提供 MWS 原生批处理、GPU 零拷贝或独立的 `SolverMRDF`。

## 验证

普通接口测试执行 `python -m pytest tests/sim_v1/test_mrdf.py`。原生测试执行 `python -m pytest tests/sim_v1/test_mrdf_native.py -s`。按需设置下表的环境变量，值均为可信 MRDF 的完整路径。未设置的案例会跳过。

| 环境变量 | 样本与检查 |
| --- | --- |
| `PHYMEO_TEST_MRDF_FULL` | SDK 原目录里的 `models/fullrobot_1119.mrdf`，与 `tests/default.csv` 比较 30 步的 15 路输出 |
| `PHYMEO_TEST_MRDF_R3` | RobotR3-32 原目录下的六轴驱动，读取配套头文件及 `models/ports.json`，核对初始运动下的力矩和重试 |
| `PHYMEO_TEST_MRDF_WHEEL` 和 `PHYMEO_TEST_MRDF_CTRL` | 四轴电驱与 `WheelRouteControl.mrdf`，在机械拒步后验证控制器与驱动的候选结果。另有一项测试使用电驱和 CUDA 上的 `SolverPhyCore(use_mujoco_tyx=True)`，需要 TYX |
| `PHYMEO_TEST_MRDF_HYD` | `BulldozerHydIntervalMacro.mrdf` 及配套头文件，零输入下检查嵌套 DLL 和两路推力重试 |
