# 测量布料与连杆之间的材料力计算

[测量工具](../../scripts/profile_material_phase_transfer.py)分别记录物理步的完整耗时、主机几何与材料装配、TYX 设备侧的计算及传输。步初、中点和步末对应不同物理状态，比较时固定输入和采样时刻。

## 运行方法

使用包含 Phymeo 当前源码和相应 TYX 后端的 Python 环境，从仓库根目录运行。脚本核对完整提交号和源码内容，依赖文件需要已纳入版本控制且无本地改动。下例使用 PowerShell 和 TYX 解释后端。

```powershell
$head = git rev-parse HEAD
$dir = Join-Path ([System.IO.Path]::GetTempPath()) ([guid]::NewGuid().ToString())
$env:PYTHONPATH = (Resolve-Path src).Path
python scripts/profile_material_phase_transfer.py --expected-head $head --worlds 1 --faces 8 --mode interpret --out "$dir/material.json"
```

- `--case uniform` 为默认值，支持 1 或 32 个世界，每个世界 2 或 8 个面。异构场景使用 `--case heterogeneous --worlds 3 --faces 8`。
- 选择 `--mode cuda` 测实际设备。不要用解释后端的时间估计 GPU 性能。
- `--warm-windows` 可设为 0 至 2，`--formal-windows` 为 1 至 3，`--steps` 为每个窗口的步数，取 1 至 4。默认依次为 2、3、4。

## 读取输出

`--out` 需要尚未使用的绝对路径。上例在同一目录写入摘要 `material.json`、原始帧 `material.frames.jsonl.gz` 及独立缓存目录 `material.cache`。每次运行应选择新路径。查看统计前先核对运行状态与实际完成的窗口数。原始记录上限按未压缩字节数计算。默认时间上限 180 秒，在调用之间检查，单个原生调用可能使实际时间更长。

若要对比单次求力中重复输入的处理方式，见[布料与连杆的输入复用](p65-cloth-link-evaluation.md)。
