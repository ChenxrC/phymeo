# 间接光离线时域重建

此工具使用 CPU 处理已采集的间接光，保留原有的
着色器、直接光、镜面和传感通道。从 SparseBackend 全分辨率引导通道提取
有实际光线采样的锚点，用双精度处理其入射光。
该工具不接受 Compact 的低分辨率引导通道。

## 采集和回放

从仓库根目录运行，准备 NumPy 和 Pillow。采集和回放的输出均需新建目录。

```powershell
python -m unittest discover -s rendering/examples/preview_temporal -p test_*.py -v
python rendering/examples/preview_temporal/collect.py --runtime rendering/examples/preview_sparse/runtime.py --prepared artifacts/rendering/nov24/vr2 --output artifacts/rendering/nov24/temporal-raw-01 --device-index 1 --start 55 --count 12 --camera detail
python rendering/examples/preview_temporal/replay.py artifacts/rendering/nov24/temporal-raw-01 --output artifacts/rendering/nov24/temporal-review-01
```

采集为同原 Panda 模型、材质、灯光、720p detail 相机、seed0、录制状态55至66，
10次预热后12次真实公共四通道 capture；每次读取实际 incoming guide，不额外capture。
它会重新采这12个状态，因为既有电影只有RGB/传感，无法从RGB恢复incoming。
`--count`仅允许2至32个连续状态。原图不重采以外推，不伪装完整300态性能。

原始输出：

- `summary.json`、`inputs.json`：真实源文件/包/DLL哈希、物理帧/相机/刚体变换、
  光/材质/信号token、采集次数和关闭状态。
- `frame-0055.npz`至`frame-0066.npz`：实际全率RGBA32F guide及原depth/ID/valid。
- `public-0055.png`至`public-0066.png`：未改色的公共RGB8原件。
- capture墙钟、guide额外同步读取、文件编码成本分别记录；不把它们称为纯GPU耗时。

离线输出 `summary.json`逐帧、逐策略保留状态计数、拒绝原因、复用观察年龄、
修改incoming的RMS与signed RGB/luminance变化。它们是**当前样本的变化量**，不是
对真值误差或降噪比例。没有独立incoming参考时，`quality_claim=false`。
默认另存姿态59、60的精确`accepted`/`traced`掩码（0/255）与`age`计数PNG；
这些不是渲染图，也不覆盖原始RGB。

## 历史复用条件

- `reset-any`：任何对象刚体变换、场景/世界/epoch/phase、光/材质/信号token、
  相机身份/内参/尺寸、断登记帧或超过100ms间隔均清历史。相机外参移动可真实重投影。
  真实机械臂连续运动可能每帧全重置，零复用必须如实报告。
- `primary-only`：允许依当前/上一刚体重投影，但无法证明被移动物体改变的二次
  遮挡/入射光可见性；每帧明确标记该限制，不能推荐为可靠GPU时域方案。
- 同正ID、有效有限正深度、两相traced、相对深度0.003、Ns dot≥0.995、往返≤0.75像素；
  公共miss必须是`+inf/ID0/valid0`，不作为背景历史。
- 当前同ID/深度/法向邻域clamp，半径在看结果前固定为源tile间距（tile4→radius4），
  至少3个实际traced支持；保留观察数上限8。年龄不是独立样本数。
- SH fallback和全部拒绝像素逐元素保持current；显露区不从别的ID继承。
- 每帧同时给一个故意错误的同屏旧图半混合负控，记录它会影响的ID/深度变化区，
  明确不是有效对应、不是产品结果；不为了展示差异挑像素。

## 真实静态场景 / 小相机运动正例

另建光学控制：冻结同一录制场景的pose59全部节点，原材质/灯/相机内参不变，
三次曝光相机沿自身+X移动0、0.1、0.2mm（在看结果前固定）。公开SceneFrame标为
新的`authored`世界/时钟，保原pose59完整来源；不冒连续物理。10次暖身加3次实际capture。
评审严格核所有原节点仍相同、相机确实按声明移动，要求两策略各至少16个历史复用像素；
记录实际instance身份，不根据画面调整步长或支持门。

```powershell
python rendering/examples/preview_temporal/collect.py --runtime rendering/examples/preview_sparse/runtime.py --prepared artifacts/rendering/nov24/vr2 --output artifacts/rendering/nov24/temporal-camera-01 --device-index 1 --mode camera-control --control-pose 59 --count 3 --camera detail
python rendering/examples/preview_temporal/replay.py artifacts/rendering/nov24/temporal-camera-01 --output artifacts/rendering/nov24/temporal-camera-review-01 --mask-poses 0 1 2
```
