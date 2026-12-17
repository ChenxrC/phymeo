# PHYMEO 测试入口

从仓库根目录执行。初次安装见[环境说明](../docs/development/environment-and-ci.md)。开发时先跑下面的冒烟集，再针对改动选择模块。单独执行 `python -m pytest` 仍然会收集整个根套件，含长时间物理轨迹和训练。

```sh
python tools/test.py smoke
python tools/test.py core
python tools/test.py mr --quality --junitxml artifacts/mr.xml
```

三个层次逐级包含，选择符合本次改动的一层即可。`smoke` 覆盖建模、步进和回退、刚体接触、可选导入、wheel 源文件检查。`core` 增加控制、状态发布、资产和柔性体模型。`mr` 再覆盖批量主机执行、碰撞和刚体惯量。快速集只选取 [tools/test.py](../tools/test.py) 中列出的文件和用例。真实构建与安装仍需运行 `scripts/verify_wheel.py`。

本地提审前建议加 `--quality`。它会依次执行 Ruff、文档链接和 TYX 导入边界检查，任一失败即返回非零。各平台构建、锁文件导出、独立数值对照和产品集成仍需分别验收。

### 产品路径和独立对照

日常套件用 PHYMEO 自主编译 URDF 和 MJCF。无需安装原生 MuJoCo、MuJoCo Warp、Warp、Newton 或旧的 `phycore_tyx` 前端。加载上述模块或跳过必测用例会使快速套件返回非零。仓库中的 `mujoco_tyx` 使用 TYX。MJCF 只是模型输入格式。

在 MR 主机检查后追加一个求解器专项可用 `python tools/test.py mr --solver phycore --junitxml artifacts/mr.xml`。后端另起进程，结果写入 `artifacts/mr.phycore.xml`。可选项如下。

| 专项 | 实际范围 | 额外条件 |
|---|---|---|
| `phycore` | 自主模型、关节驱动、MJCF include、网格重编译 | TYX CPU LLVM、llvmlite 和 [网格依赖](../requirements/phycore-compiler.txt) |
| `phycore-cuda` | 原生 Host 当前帧、质量矩阵、接触读回、RK4 实际位移、direct 和 Graph 步进及约束排序 | TYX CUDA、匹配的 GPU 和 `PHYMEO_PHYCORE_SOURCES`，无需机器人资产 |
| `xpbd` | 粒子、多世界和步进契约 | TYX CPU LLVM |
| `vbd` | 弹性网格、外力释放、批量与重试 | TYX CPU LLVM |
| `mpm` | 粒子自由落体及提交 | TYX CUDA 和实际设备 |

原生 PhyCore CUDA 应单独提供 `PHYMEO_PHYCORE_SOURCES` 指向匹配的载荷清单。FANUC 还需要 `PHYMEO_FANUC_URDF` 指向含配套网格的 URDF。示例为 `python -m pytest tests/test_phycore_measurements.py tests/test_phycore_sites.py --require-phycore-cuda`。工作区冻结轨迹另需 `PHYMEO_WORKSPACE_BASELINE`。

原生 MuJoCo 仅用于单独的对照和历史兼容测试。已梳理的外部对照以 `mujoco_reference` 标记，保留独立的几何、动力学和编译快照断言。历史实验仍有未分类模块，不能靠排除一个标记就判断全仓无外部依赖。手动 CI 默认运行 MR 主机集，`robot_oracle` 单独启用外部对照，启用后必须通过。

### 本地按改动选组

日常提交先跑 `python tools/test.py mr --quality`。改到原生 CUDA 时可直接执行
`python tools/test.py mr --quality --solver phycore-cuda --junitxml artifacts/mr.xml`，
它依次执行主机集和原生探针，分别写入 `mr.xml` 和 `mr.phycore-cuda.xml`。设备缺失、必测项跳过或加载外部引擎均会使探针失败。

要扩大覆盖面时先列清单，再按组执行。以下命令均可在开发机上独立运行。

```sh
python tools/test.py full --collect-only --inventory artifacts/tests.csv
python tools/test.py full --group collision --shard 1/4 --max-minutes 15
python tools/test.py full --group numerical --junitxml artifacts/numerical.xml
python -m pytest tests/phycore_diagnostics.py --require-phycore-cuda --junitxml artifacts/open-issues.xml
```

最后一条单独复现 3 类未解决问题，当前有 9 项失败。此文件需要显式指定，
不在默认 pytest 收集范围内。提交数值验收结果时应分别列出两份报告，详见 [数值跟踪](numerical.md)。

| 组 | 选择范围 |
|---|---|
| `product` | 与 MR 相同的主机用例，可分片，跳过会失败 |
| `solver` | 已归类的求解器、后端和耦合用例，含设备测试 |
| `sim` | `sim_v1/` 中产品主干和求解器选择集之外的公共接口测试 |
| `collision`、`scale` | 接触几何专项、多世界与长窗口专项 |
| `contacts` | `contact_laws/` 的接触响应、摩擦、碰撞历史和事务 |
| `deformables`、`robotics` | 同名目录的柔性体与耦合、机器人运动学和动力学 |
| `runtime` | `scene_runtime/` 的场景、状态、调度和回滚 |
| `native`、`benchmarks` | `native_assets/` 的资产装配和 `benchmarks_native/` 的独立冲击与后端比较 |
| `tyx` | `tyx_ops/` 的 TYX 内核和设备行为，与跨目录的 `-m tyx` 标记分开 |
| `mj-compat` | `mj_compat/` 的旧模型接口、TYX 兼容实现与接触研究，部分需要原生 MuJoCo |
| `archive` | [旧版外部求解器与运行时合同](archive/README.md)，仍保留在全量回归中 |
| `numerical` | 标有 `numerical` 的严格断言。完整选择要求 15 个关键节点都在，选中项跳过时返回非零。按标记、分片、续跑或只跑上次失败只证明所选子集 |
| `reference` | 已标注的外部对照与已知的参考模块 |
| `experiment` | `research/`、`training/` 和既有任务实验 |
| `legacy` | 未指定归属的兜底组。新增未归类模块会阻断主机回归，空组用 pytest 的无用例退出码 5 |

每个收集到的节点只属于一组。外部对照优先于数值专项，二者优先于目录规则。
CSV 的 `collected` 行是筛选后的节点，`skipped`、`failed` 行记录收集阶段缺失的模块，不能算成通过。
`product` 和 [GROUP_DIRS](../tools/test.py) 对应的组只扫描相应路径。
`solver` 和 `experiment` 在导入前跳过无关模块，求解器组也会检查产品模块里标有设备等条件的用例。
其余组从根套件筛选，可能列出无关模块的收集缺口。排查全仓缺失依赖时请使用不带 `--group` 的清单。
专项运行需检查跳过原因。原生机器人对照需另配上述 FANUC 资产和载荷，保留原始模型与显式排除连接对的独立结果。
未指定组时仍执行原始全量范围。MR 主机集或单个探针通过只证明其覆盖范围。

### 分片、续跑和失败重测

```sh
python tools/test.py full --collect-only
python tools/test.py full --shard 1/8 --max-minutes 20 --junitxml artifacts/part1.xml
python tools/test.py full --mark "slow and not cuda and not musa" --shard 2/8
python tools/test.py full --last-failed
```

`full` 保留原根套件，默认包含长轨迹和可选后端。各分片根据完整 pytest 节点 ID 的 SHA-256 分配，编号从 1 开始。分片均衡的是数量，耗时仍取决于场景。用相同版本、环境和标记跑齐所有分片，报告分别命名。手动 CI 的 `extended` 可指定 `host_shard`，主机作业仍有 30 分钟上限。

#### 监控长任务

下面先跑第 1 片。第二条命令可在另一个终端随时查看完成数、用例结果、收集缺口、最慢的十项和当前用例。

```sh
python tools/test.py full --shard 1/8 --max-minutes 20 --timeout-seconds 300 --progress artifacts/part1.jsonl --junitxml artifacts/part1.xml
python tools/regression_progress.py artifacts/part1.jsonl
```

| 参数 | 范围 | 停止时的结果 |
|---|---|---|
| `--max-minutes` | 从第一项开始，在用例之间检查整段运行时间 | 当前项结束后返回 2，打印下一项的 `--resume-from` 参数 |
| `--timeout-seconds` | 每项单独计时，包含夹具准备、测试和清理 | 到时写出 Python 线程栈并立即以非零状态退出当前测试进程。未完成的用例必须重跑 |
| `--progress` | 每项开始及结束时写入 JSONL，记录含夹具的耗时 | 保留已完成项及最后开始的节点。已有同名日志时拒绝覆盖 |

两种时间限制默认都关闭，均不含收集时间。硬超时会中断清理，可能来不及生成 XML 或更新 pytest 缓存，也不会代为终止外部程序。
给冷编译、训练和长轨迹留出足够时间。单独开启硬超时会在 `artifacts/` 生成带时间戳的日志，线程栈写在同名 `.stack` 文件中。
进度日志仅用于本地单进程回归。运行中或未正常结束时，查看命令返回非零。运行中的当前节点只表示正在执行。

中断后使用相同提交、解释器、设备和筛选条件，追加报告给出的 `--resume-from`，并为续跑另取日志和 XML 文件名。
必须核对前段的失败和跳过项。续跑成功只覆盖后段。

运行意外中断时，在原命令追加 `--resume-from "完整节点 ID"`，从该项开始重跑，找不到则报错。正常失败后用 `--last-failed` 读取当前工作区 pytest 缓存，无失败记录时不会回退到跑完整套。用 `--tyx-mode cpu_llvm` 等参数指定 TYX 并要求后端可用。

## 按改动选择

| 目录 | 职责 |
|---|---|
| `core/` | 基础步进和刚体接触。新增的短路径回归优先放在相关模块旁 |
| `distribution/` | 模块导入和打包合同 |
| `sim_v1/` | 公共建模接口、多世界复制、控制与状态发布 |
| `collision/` | 接触几何、算法精度、资源生命周期 |
| `scale/` | 批处理、长窗口、跨世界隔离与回放 |
| `training/` | 训练适配、更新与计数核对 |
| `installed/`、`wheel_consumers/` | 已安装环境或独立消费端检查，按对应脚本的说明执行 |

渲染是[独立项目](../rendering/README.md)。新测试优先放入上表对应目录，共享辅助函数放在同目录的非测试模块。
第三阶段迁移保留原文件名和测试函数名。历史日志中的路径可用 `git ls-files "tests/**/test_robot_urdf.py"` 按文件名查找。
由于分片和续跑使用完整节点 ID，切换到新目录后请重新生成清单、从头开始分片，勿混用迁移前的缓存和分片结果。

## 按后端和耗时选择

以下是 pytest 的 `-m` 表达式。先用 `python -m pytest --collect-only -q` 加路径和表达式预览范围。去掉 `--collect-only` 才执行。建议加 `--durations=20` 收集耗时。

| 用途 | 表达式 |
|---|---|
| 常规主机候选集 | `not tyx and not cuda and not musa and not slow` |
| 主机长窗口 | `not tyx and not cuda and not musa and slow` |
| PHYMEO 使用 TYX 的非硬件专属用例 | `tyx and not cuda and not musa` |
| CUDA 或 MUSA 专项 | 分别使用 `cuda` 和 `musa` |
| 全部已标记的慢测试 | `slow` |

`tyx` 表示 PHYMEO 需要该后端。用 `--require-tyx` 要求后端可用，按测试需要选择 `--tyx-mode`。设备任务先配好真实硬件、运行库、模型和外部数据。未声明的依赖仍可能导致失败或跳过，标记不能替代环境检查。

`slow` 独立于后端。首批按实测长窗口和训练任务标记整个测试函数，同一函数的短参数也会被选中。未标记不保证短时完成。默认收集不排除慢测试。

过期断言要对照当前接口、独立参考或历史变更核实。保留错误输入、精度和数值稳定性检查。缺少依赖、参考数据和实测偏差分别记录，不把已知失败直接改成跳过。
