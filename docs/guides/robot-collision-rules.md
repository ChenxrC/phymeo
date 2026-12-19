# 机器人碰撞规则

`compile_mujoco` / `compile_mujoco_xml` 返回的 `collision_source` 是来源映射快照。
保留 MjSpec 原生 geom 对象引用，编译前记录所属 body、名称和
局部序号，编译后读取对象的原生 ID。实际覆盖静态融合造成的 geom 重排，不按输出
数组顺序匹配，不重命名、不重编译一份带标签的模型，也不添加第二套 URDF 物理解析。

```python
from phymeo.builders.mujoco_compiler import compile_mujoco

record = compile_mujoco("robot.urdf", require_asset=False, instance="arm", world=0)
source = record.collision_source
if source.issues:
    raise ValueError(source.issues)
# 由调用方从来源清单明确选择，不靠 name 的隐式模糊匹配。
for row in source.geoms:
    print(row.key, row.body_name, row.geom_name, row.native_geom_id)
# first_key / second_key 必须来自上面的来源清单。
# plan = source.plan_exclusions(
#     [(first_key, second_key)], source_identity=source.identity
# )
```

`CollisionKey.world` 为显式来源 scope；body 是导入后、融合前 MjSpec body 的序号，
shape 是该 body 内导入 geom 的序号，包含保留下来的 visual geom。它不是原 URDF
`<collision>` 元素序号、native body ID 或 resident articulation key。body/geom 名称
是来源提示，可为空；名称不参与隐式查找。URDF 保留原 link 名；MJCF include/default
展开后只声明 MjSpec 来源，不声明已恢复原 include 文件/行号或原 XML 元素身份。

每份编译记录代表一个模板；`instance` / `world` 只作用于来源命名空间，不改变模型、
resident shape key 或 Runtime world 分配。相同模板的 N-world 运行不建立 N
份来源表。不同模板、实例或 world 的键不能脱离 `source.identity` 复用。
identity 包含原主文件字节散列、完整编译 MJB 散列、MuJoCo 版本、来源 scope 和映射；
include/资源改变编译结果时身份失效。原始主文件换行变化也会使身份失效。

`plan_exclusions(excluded, source_identity=...)` 接收既有 CollisionKey pair 形式，
冻结为 `CollisionExclusionPlan`：规范化 `excluded`、对应 `native_geom_pairs`、
`source_identity` 和规则 `fingerprint`。反向重复、自配对、未知键、跨 world、过期
身份、错误 pair 形状以及原生显式 contact pair 冲突均失败。输入 list 后续变化不能
修改计划；编译记录中可变 native model/spec 后续变化也不能改写快照和计划。

**这是编译合同，不是已生效的过滤配置。** 不向编译器或 runtime 提供会被忽略的
`exclude=` 参数；计划未附着到运行期模型，也不改变 masks/contact pair/source MJB。
C1 将另行增加显式消费入口，并验证计划与实际模型身份、后端能力及全部派生表。
CPU、MuJoCo-TYX、PhyCore 和 resident 路径目前都继续使用原来的执行配置。

来源对象接口缺失或 native ID 不能形成一一映射时，保留无规则编译行为，
`collision_source.issues` 明示缺口，规则规划拒绝继续。当前对象映射资格实测版本为
MuJoCo 3.8.0 / Windows / CPython 3.13.13；未声明其他版本已通过。
没有新全局缓存或可变 owner；准备复杂度为 O(B+G+P log P)，规划为
O(G+P+E log E)，其中 B/G/P/E 分别为 body/geom/原生显式 pair/新增排除数。
没有每 world 重编译，step 热路径没有新增解析、复制、同步或分配。
