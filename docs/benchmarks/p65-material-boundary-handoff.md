# 从有限布的真实边界选择接收材料地址

`--receiver-control boundary-presentation` 在原供臂连续单独承载资格成立后，从三角拓扑中只取恰被一张面引用的边。每段裁入两张实际夹指之间留有原材料厚度和接触层的轴向带，保留离当前接收器中心最近的可行材料点。依真实欧氏距离尝试，对舍入量级并列按规范化端点编号决定先后。每个候选调用原带关节限位的肩/肘逆解，使用当前实测指位，在关节坐标段上检查接收器所有有限胶囊与整张当前材料片的层净空。检查把当前布形状固定在本次选择输入，后续每个实际接近控制和物理子步继续用运动布、刚臂及有限背衬。[边界选点](../../src/phymeo/control/boundary_edge.py) · [真实腕与杆的认证](../../src/phymeo/experiments/handoff_boundary.py)

找到合格地址后，同次尝试始终使用原端点及比例来插值当前节点和速度。材料点离开轴向带时等待，进入两个有限指面足印才允许闭指，持载仍要求原力门。没有合格地址时公开各已试点的逆解或结构阻挡原因。每条边只试一个裁剪后的最近点，检查覆盖这条关节直线路径；未搜索同一边的所有站位、其他逆解支路或任意三维臂路径。两种原固定目标及物性不变。[控制接入](../../src/phymeo/experiments/handoff_reception.py) · [原双臂同状态对照](p65-planar-soft-handoff.md)

## 复现

```powershell
python scripts/benchmark_planar_handoff.py full-tilted.json.gz boundary-pilot.json.gz --boundary --frames 12
python scripts/audit_boundary_handoff.py boundary-pilot.json.gz paired-tilted.json.gz boundary-audit.json
```

## 独立几何留出

对角线切开的方片与含中心节点的四面扇形网格都只给出相同四条外缘。候选等距时，一根盖住首条边中点的有限杆让两种网格都选中 (0, 3; 0.5)；整体循环转轴并平移后结果不变。另一斜三角仅有一段位于轴向带内，选中的是边上内点；整片沿夹指轴平移后没有候选。重复面、三面共边、仅共顶点的夹缝和无边界闭壳均显式拒绝。

真实安装式受爪另配一张 3×2 节点、12×5 mm 的有限材料片作为几何留出。把角点放在两指中点，原关节逆解和有限胶囊检查接受材料边 (0, 1; 0)。将整片移出轴向窗口，已选材料仍为同一地址但足印不合格。取注册腕胶囊轴与 y=0 的交点，将相同小片置入该处，6 条边在轴向均有候选，有限腕的起始实体占用阻止了选取。以上为几何/可达性检查；下面另列有实际质量、驱动与受力的原布窗口。专项与原控制回归（本地产物 `artifacts/p65-boundary-material-handoff-20261105-01/core/final.json`） · [原始冻结用例](../../tests/deformables/test_boundary_material_handoff.py)

## 原 2° 布的真实分支

先导从原 0.49 s 的双臂 q/v 和全部 21 节点 x/v 开始，分支前 36 帧控制输入逐项相同。原接收材料边 (13, 20) 此刻两端的 y 分别为 52.897 和 74.426 mm，超过当前开口。16 条真实边界的 6 条边在轴向有站位，按次序试了六个边地址。最近的两个地址分别为 (2, 3; 1) 和 (3, 4; 0)，二者对应同一材料节点 3，均被 B_fore/face_17 拦住；其后三个地址被腕到 0 或 12 号面的路径阻挡。第六个地址落在 (14, 15) 上，测得距指面中心 156.589 mm，从当前 q 到该可执行 IK 目标的静态全片净空合格。原始候选与实际先导（本地产物 `artifacts/p65-boundary-material-handoff-20261105-01/window-pilot.json.gz`）

先导还保留了一个严格边界的浮点反例。按线性裁剪得到的比例 0.406172213273788 在插值回原坐标后，比原 3 mm 轴向余量少了 8.67×10⁻¹⁹ m，因此首控制帧等待。重新用实际材料坐标检验，向轴向中部取相邻可表示比例 0.40617221327378794 即通过严格判据。正式窗口从相同 0.49 s 状态重启，沿此地址独立推进。首错坐标与相邻比例（本地产物 `artifacts/p65-boundary-material-handoff-20261105-01/roundoff/stdout.log`） · 修复后的二十项专项及旧控制（本地产物 `artifacts/p65-boundary-material-handoff-20261105-01/core-v2/final.json`）

正式窗口 0.49–0.83 s 的 34 个输入帧全部跟踪同一个材料地址。最后一条已施加的输入在 0.82 s，此时目标 y=4.888 mm，原 3 mm 预留以外仍余 5.112 mm。B 腕/杆相对整片的最近层间隙，在 0.83 s 从固定目标 N6 的 −0.926 mm（右杆/0 号面）变为 +21.258 mm（腕/13 号面）；原历次受阻的腕/2 号面间隙从 3.832 增至 48.289 mm。没有任何该窗口的 B 结构或指垫载荷，B 尚未双侧持布；A 的 4,352 个物理子步均双侧超过 0.20 N。两案末态材料节点最大位置差为 9.331 mm。用所有实际指面、桌面、结构力和重力积到每个 10 ms 帧末，布动量残差最大分量 1.40×10⁻¹⁷ N·s。所有 276 对自接触逐步登记，关节限位违反为零。完整同状态轨迹（本地产物 `artifacts/p65-boundary-material-handoff-20261105-01/window-address-verified.json.gz`） · 独立节点、冲量和几何审计（本地产物 `artifacts/p65-boundary-material-handoff-20261105-01/verified-audit-result.json`）

通用材料边选择接受整体转轴和平移。此实验的机臂适配器只接受已注册的同一台平面接收机械手与沿世界 y 的指面轴；给定不同模型或非平面轴时会拒绝。最终适配源码在原真实 0.49 s 状态重算得完全相同的六个候选及材料比例。安装式约束与留出（本地产物 `artifacts/p65-boundary-material-handoff-20261105-01/hardware-green/final.json`） · 原状态选择复核（本地产物 `artifacts/p65-boundary-material-handoff-20261105-01/final-address/stdout.log`）

## 从已接受 0.83 s 状态继续

```powershell
python scripts/benchmark_planar_handoff.py full-tilted.json.gz boundary-final.json.gz --boundary --resume boundary-at-0.83.json.gz --stop-time 1.12
python scripts/audit_boundary_handoff.py boundary-final.json.gz paired-tilted.json.gz boundary-final-audit.json --resume-prefix boundary-at-0.83.json.gz
```

恢复时读取原先 34 帧的实际双臂关节与布节点，重建单独承载计数、两臂目标、指驱动历史、冻结的材料地址及结构候选。逐项比较原电机力、关节和工具目标、材料观测及时间，核验 0.83 s 末状态哈希后再做新的物理积分。故意更改第一条受载观测的材料比例，或改写端点状态摘要，均在启动续窗前拒绝，未创建结果轨迹。持久化数据篡改负控（本地产物 `artifacts/p65-boundary-material-handoff-20261105-01/resume-reject/stdout.log`）

实际恢复了原 0.83 s 的末状态、固定地址和电机历史，新积分 29 个控制帧、3,712 个物理子步至 1.12 s。独立审计逐值核对原 34 帧以及已记录的指面、背衬、结构和布自接触子步。续段 29 条命令均为 `approach`，没有进入闭指、共享承载或原连续失持终止条件，采取原定时间上限结束。全段 8,064 个子步中 A 两指法向均超过 0.20 N，B 两指及结构实际外力均为零；此前固定边 N6 的 A 双侧法向资格在 1.061484 s 结束。续算原始轨迹（本地产物 `artifacts/p65-boundary-material-handoff-20261105-01/window-rendezvous-final.json.gz`） · [同时间段固定边实测](p65-planar-soft-handoff.md)

| 已接受状态 | 材料到指面中心的 x/z 距离 | 当前轴向余量（扣除 3 mm） | 最小有限边侧余量 |
|---|---:|---:|---:|
| 0.83 s，恢复点 | 47.530 mm | +5.416 mm | −14.415 mm |
| 0.88 s，最近中心 | 32.328 mm | +7.604 mm | −13.132 mm |
| 0.92 s，最接近两指共同足印 | 37.205 mm | +8.907 mm | −5.791 mm |
| 1.12 s，窗口末 | 75.221 mm | +3.377 mm | −51.310 mm |

负侧余量表示材料点还在至少一张有限多边形的边界外。原捕捉条件需要 +3.5 mm；在所有续段控制采样中最接近时仍缺 9.291 mm。末态 B 结构对整片都有正间隙，最近为右杆到 13 号面 +89.467 mm；与同刻固定边控制相比，布节点最大位置差 44.691 mm。此窗证明改变真实材料地址和动作可以清开杆体，仍欠缺在可用时刻同时满足两指有限足印的 x/z 会合。逐值前缀审计、真实足印与受力（本地产物 `artifacts/p65-boundary-material-handoff-20261105-01/continuation-audit-result.json`）
