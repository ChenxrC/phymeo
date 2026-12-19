# 单次布料与连杆求力中的输入复用

在配置了布料和连杆接触材料时，可以通过 `ClothLinkContacts(..., local_reuse=True)` 或 `CompliantClothContactProgram(..., cloth_link_local_reuse=True)` 开启。默认关闭。缺少材料配置时不能单独启用这项功能。

一次求力可共享三角面顶点位置、按材料编号排序的节点速度、胶囊端点和连杆速度等输入。步初、中点和步末各自计算。换状态、改变几何或拒步重试时不沿用上次的值。开关不改变接触法则、扫掠判定和载荷记录的定义。

## 对比两种方式

使用[材料力测量](p65-material-phase-transfer.md)所述的源码与 TYX 环境。在仓库根目录执行以下 PowerShell 命令。输出文件、原始帧和缓存需要各自独立、尚未使用的绝对路径。

```powershell
$head = git rev-parse HEAD
$dir = Join-Path ([System.IO.Path]::GetTempPath()) ([guid]::NewGuid().ToString())
$env:PYTHONPATH = (Resolve-Path src).Path
python scripts/benchmark_cloth_link_evaluation.py run --expected-head $head --mode interpret --worlds 1 --pair 1 --implementation scalar --out "$dir/scalar.json"
python scripts/benchmark_cloth_link_evaluation.py run --expected-head $head --mode interpret --worlds 1 --pair 1 --implementation reuse --out "$dir/reuse.json"
```

`scalar` 逐次计算输入，`reuse` 在当次求力中共享输入。示例演示一组调用。正式对比请用 `--mode cuda` 和独立进程，在 1、32 个世界分别执行三组。第 1、3 组先运行 `scalar`，第 2 组先运行 `reuse`。避免进程时间重叠。

[对比工具](../../scripts/benchmark_cloth_link_evaluation.py)的 `summarize` 子命令接收 `--profiles` 后的 12 个摘要文件绝对路径，以及 `--expected-head` 和新的 `--out`。比较前核对源版本和物理输出。设备内核时间只是完整步进时间的一部分。
