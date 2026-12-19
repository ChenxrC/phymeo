# 有界多站点 IK 与双臂跟踪

`solve_multi_site_ik` 为一个固定基座标量 RobotModel 生成关节目标。每个 `SiteIKTarget` 可指定站点世界位置，以及完整世界姿态或单根世界指向。安装点、安装 XYZW 和局部指向均相对于已有 RobotSite。单轴指向允许绕该轴自由滚转。完整姿态使用站点到世界的 XYZW 四元数。q 与 −q 表示同一朝向。[公共入口](../../src/phymeo/control/site_ik.py)

```python
from phymeo.control.site_ik import SiteIKTarget, solve_multi_site_ik
from phymeo.sensors import RobotSite

targets = [
    SiteIKTarget(RobotSite(left_link, left_offset), position_world_m=left_target),
    SiteIKTarget(RobotSite(right_link, right_offset, right_mount),
                 position_world_m=right_target, orientation_world_xyzw=right_rotation),
]
solution = solve_multi_site_ik(model, seed, targets, limits=joint_limits)
goal_q = solution.configuration
```

## 几何、权重和关节界

一次 FK 计算各目标点和安装朝向，线/角雅可比复用同一个树几何。位置残差以 m 计，姿态误差取 SO(3) 最短旋转角，单轴误差取两单位向量的夹角，均为 rad。位置、姿态/方向权重乘相应残差和雅可比行。每个正权通道须分别满足自己的物理容差才算收敛。零权通道保留实际误差读数。整体 `weighted_error` 为各加权残差的二范数。

有界阻尼最小二乘同时考虑各活动关节的可用区间。碰到边界后可将剩余位移分配给其他列，若梯度改向也可释放边界。外层用真实 FK 代价回溯，步幅采用原生关节坐标。只有活动坐标投影到给定盒内。`active_bounds` 报告返回点上达到界限的活动关节。`conflicting_pairs` 列出同一刚体上的目标违反固定点距、姿态或指向夹角等必要条件的目标对。普通局部停止和迭代预算耗尽只描述该次求解。每项 `residuals` 均对应返回配置的实测，不以优化代价替代各站点误差。
