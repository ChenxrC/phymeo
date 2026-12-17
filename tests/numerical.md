# 原生 CUDA 数值问题跟踪

2026-12-17 在 RTX 5060 Laptop GPU、CPython 3.13.16 和同一份原生 Host、载荷上复测。
迁移前的 `676986dd` 和治理后的旧测试均为 2/15 通过，失败节点集合一致。
保留全部 15 个节点、`atol=1e-6, rtol=0` 及重置重放的逐值断言。
其中 FANUC 改回原始 URDF 的物理参数，接触坐标系由官方 Warp 按相同网格和位姿独立计算。
**旧夹具额外注入电机参数时仍有原生 CUDA 停滞，见下方独立复现。**

## 复跑

设置 `PHYMEO_PHYCORE_SOURCES` 指向匹配的载荷清单，`PHYMEO_FANUC_URDF` 指向配套网格齐全的原始 URDF。
在有 TYX 和 CUDA 的开发机上独立执行，保留逐项 XML 和日志。

```sh
python tools/test.py full --group numerical --junitxml artifacts/numerical.xml
```

完整数值组按节点名核对三种世界数和三组测试的 15 个必测组合。模块缺失、标记误删、
参数漏收或必测项跳过都会使验收失败。分片、标记筛选、续跑和只跑上次失败不作整组证明。

### 仍可复现的 9 项诊断

下列命令单独执行。原生求解器未承诺默认模式可逐值重放，旧电机输入也与公共 URDF 默认值不同。
诊断文件不由 pytest 自动收集。它沿用原断言和容差，不设 `xfail`，有差异就返回非零。
评审数值修复时同时报告本命令和上方回归命令的结果。

```sh
python -m pytest tests/phycore_diagnostics.py --require-phycore-cuda -v --tb=short --junitxml artifacts/open-issues.xml
```

| 2026-12-17 复验 | 失败数 | 观察 |
|---|---:|---|
| Panda 默认顺序下独立单缓冲与双缓冲 | 3 | 与排序组共用比较函数。1、8、64 世界首次超差的 qacc 最大差为 6.20e-6、1.31e-6、2.86e-6 |
| FANUC 旧电机参数，开关排序各一次 | 2 | 三步后关闭时 58/64、开启时 64/64 世界无运动。属于动力学异常 |
| 五箱接地，direct 和 Graph，开关排序各一次 | 4 | 80 行，第二步广义约束力的跨次最大极差从 5.72e-6 降至 2.86e-6，仍大于 1e-6 |

这 9 项是扩展复现组合，和历史 13 项有重叠，不能累加统计。

仅核对本批次时可执行下面的命令。必须确认 15 项都运行，缺资产或设备不算通过。

```sh
python -m pytest tests/test_phycore_runtime.py tests/test_phycore_collision.py -m numerical --require-phycore-cuda -v --tb=short
```

## 按首个失败断言分类

只有在同一初态、物理参数和参考输入下，对照独立参考解才能判断物理精度。
“两个使用同一载荷的运行时相等”验证的是状态迁移和重复性，不能独立证明精度。
下表的 13 项按首次失败互斥计数。旧夹具中的停滞和输入差异分开跟踪。

| 测试与模型 | 世界数 | 原失败项 | 首个差异和处理 |
|---|---|---:|---|
| `test_robot_forward_and_masked_reset_native_state`，FANUC | 1、8、64 | 3 | 动力学行为。施力三步后无运动，断言未进入局部 reset。公共 URDF 模型单独验证运动和重置。 |
| `test_robot_dual_bank_matches_native_single_bank`，FANUC | 1、8 | 2 | 动力学行为。两份状态可以一致却都不动，未通过六步后的运动断言。 |
| 同上，FANUC | 64 | 1 | 混合。首步位置差约 3.78e-5，旧夹具下停滞的世界集合受行序影响。须同时检查运动和重放。 |
| 同上，显式排除相邻连接对的 FANUC | 64 | 1 | 重复性。旧夹具第二步加速度差约 3.81e-6。当前夹具已切换公共 URDF 参数，不能只归功于排序。 |
| 同上，Panda | 1、8、64 | 3 | 重复性。初始或首步加速度超差。两份独立原生单缓冲同样出现，稳定约束顺序后通过。 |
| `test_fanuc_finite_pose_convex_collision` | 1、8、64 | 3 | 参考输入。8 对几何、距离和位置一致，坐标系最大差约 1.94e-6。匹配碰撞输入后通过。 |

### 测试契约和开关

默认不排序。公共 URDF 施力、局部重置、冻结接触和解析滑块继续走默认路径。
独立单缓冲与双缓冲逐步对照、严格重放以及独立实例的 Graph 对照显式开启
`sort_constraints=True`。参与比较的两个 bank 或实例使用同样的设置。
未排序的重复运行也要保留原始差值，不能把轨迹差异直接当成相对物理真值的误差。

切换默认值后，在修改测试调用前原样跑 15 项，12 项通过。Panda 在 1、8、64 世界
首次失败的加速度差分别为 6.20e-6、1.31e-6 和 2.74e-6。显式开启后，9 项单缓冲与双缓冲
对照、另行开启排序核对的 3 项 FANUC 运动和重置、3 项冻结碰撞均通过。原子分配的顺序可变，
复跑时最早失败的步号、世界和差值可能变化。下文的五箱反例也表明排序仅覆盖部分重复性问题。

显式排除模型在 1、8 世界的双缓冲对照通过，保留为对照。原始模型的基座与首段连杆初始穿透约 67 mm，
详见[装配记录](../docs/architecture/native-assembly.md)。显式排除只用于隔离影响，不能代替原始模型的结果。
两个运行时测试在 [test_phycore_runtime.py](test_phycore_runtime.py)，冻结对照在
[test_phycore_collision.py](test_phycore_collision.py)。

## 原生约束顺序

Panda 的两份独立单缓冲在 64 个世界中有 56 个初始行序不同，加速度最大差 2.74e-6。
按物理对象配对后行输入一致。原生 Host 的原子分配使行顺序可变，FP32 归约结果随之变化。
显式开启后，PHYMEO 在原生约束组装完成、进入求解前用 TYX 并行排序。仅处理稠密金字塔模型，
在同类连续行内重排关节限位、自由度摩擦及接触。接触按几何对和世界坐标排序，
同键按原行号打破平局，保留同一接触的摩擦方向顺序，同步回填接触地址、雅可比和行参数。
稀疏、椭圆锥和 mujoco_tyx 保持原路径。

每个世界由一个线程块负责，按实际行数在设备端选择路径。根据容量选择 256、512 或 768 线程的排序内核，
活动行数超过 768 时改用全局工作区按列搬移，避免复制整份雅可比。容量超过 768 的 bank 在捕获前额外预留
每行 12 字节的工作区和第二次内核启动。两条路径均不回读行数，容量溢出仍由 Host 处理。
`test_native_order_keeps_pyramid_lanes_and_world_local_addresses` 在 direct 和 CUDA Graph
下逐值检查多世界混合行、空世界、65 至 1089 行逆序限位及 64 至 1088 行接触。

### 未解决的五箱接地反力偏差

在 64 个世界中分别放置一个地面和 5 个自由箱体，中心为 `(i, 0, 0.099)` 米，
`i=0..4`，半边长均为 0.1 米，质量均为 1 kg。使用 Euler、2 ms、稠密雅可比、
`nconmax=njmax=128`，每次 reset 后连续推进两次单步。每世界有 80 行金字塔接触。

在上述载荷上，开启排序后第二步重复运行时接触几何、点位、J、D、aref、vel、pos、Jqvel
和 qacc_smooth 逐值相同。原生 Newton 求解迭代数仍为 2 或 3。每种模式重置后重复
10 次，direct 和 CUDA Graph 的 qfrc_constraint 最大极差均由关闭时的 5.72e-6
降到开启时的 2.86e-6，仍超过 1e-6。独立 NumPy 字典序替代 TYX 排序的 direct
对照也出现 2.86e-6 的差异。原生求解器的 FP32 代价原子累加和
按代价下降量判停仍需核查。稳定行序不能保证该场景求解结果逐位一致。

## 冻结接触的两个输入

[旧文件](fixtures/fanuc_frozen_contacts.json)保留原值，用 MuJoCo 3.8.0 CPU 正运动学、
主轴网格和凸包邻接搜索生成。只在官方 Warp 关闭邻接搜索，几何对 (0,5) 的坐标系就会差 2.04e-6。
仅将 CPU 正运动学换成 Warp CUDA 全前向，最大差约 3.00e-6。

[新增文件](fixtures/fanuc_authored_frames.json)记录原生 FP32 碰撞输入位姿和官方 Warp 的坐标系输出。
[独立对照](phycore_collision_oracle.py)从原始 STL 重建顶点，先对照 CPU 正运动学检查位姿
（最大差 2.38e-7），再按 PHYMEO 的无邻接表路径运行官方 Warp 碰撞。相同输入下八对的距离、
位置、坐标系均逐值一致。原生测试额外检查每世界的几何位姿，距离和位置仍逐项比较旧文件。
可在装有 MuJoCo 3.8.0、MuJoCo-Warp 3.8.0.3 和 Warp 1.13.0 的独立参考环境运行
`python -m pytest tests/test_phycore_collision.py -m mujoco_reference` 复核 MJB 哈希和两组数据。

## 未关闭的旧参数组合

原来通过 `scalar_pd` 加入 URDF 未声明的 `armature=0.01` 和 `frictionloss=1e-5`。
公共导入在本资产上二者均为零，未更改底层适配器默认值。旧组合仍可用下列代码复现。
将仓库的 `src` 和 `tests` 加入 Python 搜索路径，使用与前面相同的资产和载荷环境变量。

```python
import os
import numpy as np
from phycore_cases import robot_template
from phymeo import PhyCorePayload, PhyCoreRuntime

record = robot_template("fanuc", legacy_scalar=True).compilation
payload = PhyCorePayload.from_sources(os.environ["PHYMEO_PHYCORE_SOURCES"])
for tyx in (False, True):
    with PhyCoreRuntime(record, device="cuda:0", payload=None if tyx else payload,
                        use_mujoco_tyx=tyx, nworld=64, nconmax=128) as runtime:
        for _ in range(3):
            runtime.step(qfrc_applied=np.full((64, 6), .03, dtype=np.float32))
            v = runtime.snapshot()["qvel"]
            print(tyx, np.all(v == 0, axis=1).sum(), np.abs(v).max())
```

历史对照两端均用 Newton 算法、2 ms 和 10 行约束。当时原生 CUDA 三步均有 64 个世界静止，
mujoco_tyx CUDA 无静止世界，第三步最大绝对关节速度为 0.12696649 rad/s。
原生两份独立单缓冲也停滞，首步平滑加速度峰值约 21.22，约束行力峰值约 3.45e7。
只移除转子惯量或只移除干摩擦均恢复运动。下一步应在原生求解器检查热启动、代价下降和停止原因。
现有证据不足以将问题归到某一条 CUBIN 指令。此项不能用公共模型回归通过来关闭。

本次在同一原生 CUDA 载荷下只切换约束排序。以第 3 步六个速度分量全为零统计，
旧夹具关闭排序时有 58/64 个世界停滞，开启时为 64/64。改用公共 URDF 参数后，
两种模式均为 0/64，最大绝对关节速度均为 1.4115044 rad/s。停滞数量是本次观测，
不作为验收基准。另以 2 kg 无重力滑块、64 世界、分世界恒力、2 ms 步长独立核对
第 10 步半隐式 Euler 的速度和位置，两种配置对离散解析解的最大绝对差分别为
1.04e-7 m/s 和 1.12e-9 m。滑块用于核对施力与积分，不能证明接触求解精度。
