# 原始资产逐文件核查

2026-12-10，PHYMEO `0a3de136`。从原文件和配套资源直接使用公共 ModelBuilder，保留默认初态、重力和控制。“读回”表示获得接受回执、1 ms 时刻、有限的关节位置和速度，并从已接受状态计算出表列数量的有效具名刚体世界位姿。资产哈希标记原始主文件。跨后端数值与各格式统计见[兼容性矩阵](multibody-compatibility.md)。

来源含 PHYMEO 仓内文件、Newton 1.2.0 示例、Newton 资产缓存中的 H1 与 UR10、P2PE 仓内 FANUC 及原始 poser 附件。外部文件按资产包内路径标识。

| 资产 | SHA-256 前缀 | CPU LLVM | TYX CUDA | 原生 CUDA | 读回刚体数¹ | 首个阻塞或读回范围 |
| --- | --- | --- | --- | --- | ---: | --- |
| `assets/fanuc/fanuc_r2000ic_165f.urdf` | `1ae7c382f7e0` | 读回 | 读回 | 读回 | 7 | `6 轴可读，数值差异见矩阵` |
| `newton/examples/assets/ant.usda` | `4099ee45b4ed` | 导入失败 | 导入失败 | 导入失败 | — | `/ant: unsupported physics property physxArticulation:enabledSelfCollisions` |
| `newton/examples/assets/axis_cube.usda` | `9bf0c535b7ac` | 导入失败 | 导入失败 | 导入失败 | — | `/AxisCube: rigid-body transform cannot include scale` |
| `newton/examples/assets/boxes_fourbar.usda` | `5e4ae9c43b13` | 导入失败 | 导入失败 | 导入失败 | — | `/boxes_fourbar/RigidBodies/body_1: unsupported physics property physics:angularVelocity` |
| `newton/examples/assets/cartpole_single_pendulum.usda` | `3b178ac6a264` | 导入失败 | 导入失败 | 导入失败 | — | `E_DEPENDENCY: frozen USD subset excludes external composition` |
| `newton/examples/assets/cartpole.usda` | `6adc6e913916` | 导入失败 | 导入失败 | 导入失败 | — | `/cartPole: unsupported physics property physxArticulation:enabledSelfCollisions` |
| `newton/examples/assets/humanoid.usda` | `7c530fa4abe9` | 导入失败 | 导入失败 | 导入失败 | — | `/physicsScene: unsupported physics property physxScene:broadphaseType` |
| `newton/examples/assets/nv_ant.xml` | `5683bb971ce9` | 导入失败 | 导入失败 | 导入失败 | — | `MJCF scalar profile contains unsupported <custom>` |
| `newton/examples/assets/nv_humanoid.xml` | `3eba1b6a810d` | 导入失败 | 导入失败 | 导入失败 | — | `asset contains unsupported <subtreelinvel>` |
| `newton/examples/assets/sensor_contact_scene.usda` | `8120b527cb6a` | 导入失败 | 导入失败 | 导入失败 | — | `/env/Flap: rigid-body transform cannot include scale` |
| `newton/examples/assets/tabletop.xml` | `bc30b5e11511` | 首步失败 | 首步失败 | 读回 | 18 | `CPU LLVM 的 primitive_narrowphase 移位、TYX CUDA 的 TILE_SIZE 静态表达式；原生读到 126Q/108V` |
| `poser_joint_handles_effective_lock.urdf` | `8332bbf95373` | 读回 | 读回 | 读回 | 8 | `位置和速度有限` |
| `src/mujoco_tyx/test_data/actuation/actuation.xml` | `7f6e08971253` | 导入失败 | 导入失败 | 导入失败 | — | `imported MJCF option contains unsupported attribute(s) ['iterations', 'ls_iterations']` |
| `src/mujoco_tyx/test_data/actuation/actuators.xml` | `e8da8b062bb3` | 导入失败 | 导入失败 | 导入失败 | — | `imported MJCF option contains unsupported attribute(s) ['iterations', 'ls_iterations']` |
| `src/mujoco_tyx/test_data/actuation/adhesion.xml` | `4858611fa1bb` | 导入失败 | 导入失败 | 导入失败 | — | `asset::__geom_1_0 contains unsupported attribute(s) ['margin']` |
| `src/mujoco_tyx/test_data/actuation/muscle.xml` | `a01622241a81` | 导入失败 | 导入失败 | 导入失败 | — | `MJCF body requires a nonempty name` |
| `src/mujoco_tyx/test_data/actuation/position.xml` | `c870ae002216` | 导入失败 | 导入失败 | 导入失败 | — | `imported MJCF option contains unsupported attribute(s) ['iterations', 'ls_iterations']` |
| `src/mujoco_tyx/test_data/actuation/site.xml` | `111966edd934` | 导入失败 | 导入失败 | 导入失败 | — | `MJCF body requires a nonempty name` |
| `src/mujoco_tyx/test_data/actuation/slidercrank.xml` | `e08ae4878f0f` | 导入失败 | 导入失败 | 导入失败 | — | `MJCF body requires a nonempty name` |
| `src/mujoco_tyx/test_data/actuation/tendon_force_limit.xml` | `edc0af885ff8` | 导入失败 | 导入失败 | 导入失败 | — | `MJCF body requires a nonempty name` |
| `src/mujoco_tyx/test_data/aloha_pot/scene.xml` | `f1f48dc6276f` | 导入失败 | 导入失败 | 导入失败 | — | `MJCF scalar profile contains unsupported <visual>` |
| `src/mujoco_tyx/test_data/collision_sdf/cow.xml` | `b9ff401b5fed` | 导入失败 | 导入失败 | 导入失败 | — | `MJCF scalar profile contains unsupported <extension>` |
| `src/mujoco_tyx/test_data/collision_sdf/mesh.xml` | `6d5b84840437` | 导入失败 | 导入失败 | 导入失败 | — | `MJCF scalar profile contains unsupported <extension>` |
| `src/mujoco_tyx/test_data/collision_sdf/nutbolt.xml` | `87e7c69d6043` | 导入失败 | 导入失败 | 导入失败 | — | `MJCF scalar profile contains unsupported <extension>` |
| `src/mujoco_tyx/test_data/collision_sdf/scene.xml` | `a6cbe6cbf09f` | 导入失败 | 导入失败 | 导入失败 | — | `MJCF scalar profile contains unsupported <statistic>` |
| `src/mujoco_tyx/test_data/collision_sdf/tactile.xml` | `4d6750a77fe3` | 导入失败 | 导入失败 | 导入失败 | — | `asset contains unsupported <tactile>` |
| `src/mujoco_tyx/test_data/collision_sdf/torus.xml` | `deb408c4fa6d` | 导入失败 | 导入失败 | 导入失败 | — | `缺少碰撞资源 torus.obj` |
| `src/mujoco_tyx/test_data/collision.xml` | `79ec18e870d4` | 导入失败 | 导入失败 | 导入失败 | — | `MJCF body requires a nonempty name` |
| `src/mujoco_tyx/test_data/constraints.xml` | `36e6ae5a710b` | 导入失败 | 导入失败 | 导入失败 | — | `imported MJCF option contains unsupported attribute(s) ['impratio', 'iterations', 'ls_iterations']` |
| `src/mujoco_tyx/test_data/convex_collision/box100.xml` | `0cbc74bebe29` | 导入失败 | 导入失败 | 导入失败 | — | `MJCF scalar profile contains unsupported <visual>` |
| `src/mujoco_tyx/test_data/flex/floppy.xml` | `721bf86023d3` | 导入失败 | 导入失败 | 导入失败 | — | `MJCF scalar profile contains unsupported <include>` |
| `src/mujoco_tyx/test_data/flex/multiflex.xml` | `21112c624136` | 导入失败 | 导入失败 | 导入失败 | — | `MJCF scalar profile contains unsupported <visual>` |
| `src/mujoco_tyx/test_data/flex/rope.xml` | `9a32eb92c6d9` | 导入失败 | 导入失败 | 导入失败 | — | `MJCF scalar profile contains unsupported <visual>` |
| `src/mujoco_tyx/test_data/flex/scene.xml` | `8b5e37baf8c5` | 导入失败 | 导入失败 | 导入失败 | — | `MJCF scalar profile contains unsupported <statistic>` |
| `src/mujoco_tyx/test_data/hfield/hfield.xml` | `371f44288723` | 导入失败 | 导入失败 | 导入失败 | — | `MJCF asset contains unsupported <hfield>` |
| `src/mujoco_tyx/test_data/humanoid/humanoid.xml` | `0a85cb5b1d86` | 导入失败 | 导入失败 | 导入失败 | — | `MJCF scalar profile contains unsupported <visual>` |
| `src/mujoco_tyx/test_data/humanoid/n_humanoid.xml` | `46633c48e6de` | 导入失败 | 导入失败 | 导入失败 | — | `MJCF scalar profile contains unsupported <size>` |
| `src/mujoco_tyx/test_data/jdotv/connect_2d.xml` | `c7262bdb1e6b` | 读回 | 读回 | 读回 | 1 | `默认 qpos0，1 ms 的位置和速度有限` |
| `src/mujoco_tyx/test_data/jdotv/connect_3d.xml` | `e2b83209183d` | 读回 | 读回 | 读回 | 2 | `默认 qpos0，1 ms 的位置和速度有限` |
| `src/mujoco_tyx/test_data/jdotv/weld_3d.xml` | `3887650a770a` | 读回 | 读回 | 读回 | 2 | `默认 qpos0，1 ms 的位置和速度有限` |
| `src/mujoco_tyx/test_data/mug/mug.xml` | `96e2bdf3c2e8` | 导入失败 | 导入失败 | 导入失败 | — | `MJCF scalar profile contains unsupported <visual>` |
| `src/mujoco_tyx/test_data/pendula.xml` | `8c77a276530d` | 导入失败 | 导入失败 | 导入失败 | — | `imported MJCF option contains unsupported <flag>` |
| `src/mujoco_tyx/test_data/primitives.xml` | `540ee7ed41cf` | 导入失败 | 导入失败 | 导入失败 | — | `MJCF scalar profile contains unsupported <visual>` |
| `src/mujoco_tyx/test_data/ray.xml` | `dc2864b5e55e` | 导入失败 | 导入失败 | 导入失败 | — | `MJCF scalar worldbody contains unsupported <light>` |
| `src/mujoco_tyx/test_data/skybox/checker.xml` | `5acd8454c731` | 导入失败 | 导入失败 | 导入失败 | — | `MJCF scalar profile contains unsupported <visual>` |
| `src/mujoco_tyx/test_data/skybox/gradient.xml` | `b73e6554dcc4` | 导入失败 | 导入失败 | 导入失败 | — | `MJCF scalar profile contains unsupported <visual>` |
| `src/mujoco_tyx/test_data/tendon/armature.xml` | `2b6041e8e2b5` | 导入失败 | 导入失败 | 导入失败 | — | `MJCF body requires a nonempty name` |
| `src/mujoco_tyx/test_data/tendon/damping.xml` | `a957f89ef3fb` | 导入失败 | 导入失败 | 导入失败 | — | `MJCF body requires a nonempty name` |
| `src/mujoco_tyx/test_data/tendon/fixed_site.xml` | `34119f9384a0` | 导入失败 | 导入失败 | 导入失败 | — | `MJCF body requires a nonempty name` |
| `src/mujoco_tyx/test_data/tendon/fixed.xml` | `d1b9922352fa` | 导入失败 | 导入失败 | 导入失败 | — | `MJCF body requires a nonempty name` |
| `src/mujoco_tyx/test_data/tendon/pulley_fixed_site.xml` | `55acc59e4ba0` | 导入失败 | 导入失败 | 导入失败 | — | `MJCF body requires a nonempty name` |
| `src/mujoco_tyx/test_data/tendon/pulley_site_fixed.xml` | `0f15a6c19702` | 导入失败 | 导入失败 | 导入失败 | — | `MJCF body requires a nonempty name` |
| `src/mujoco_tyx/test_data/tendon/pulley_site.xml` | `e4af6feee9c4` | 导入失败 | 导入失败 | 导入失败 | — | `MJCF body requires a nonempty name` |
| `src/mujoco_tyx/test_data/tendon/pulley_wrap.xml` | `51cf3efeef85` | 导入失败 | 导入失败 | 导入失败 | — | `MJCF body requires a nonempty name` |
| `src/mujoco_tyx/test_data/tendon/site_fixed.xml` | `b57a08ee1d3b` | 导入失败 | 导入失败 | 导入失败 | — | `MJCF body requires a nonempty name` |
| `src/mujoco_tyx/test_data/tendon/site.xml` | `aace2cb6baac` | 导入失败 | 导入失败 | 导入失败 | — | `MJCF body requires a nonempty name` |
| `src/mujoco_tyx/test_data/tendon/tendon_limit.xml` | `4ac19402378f` | 导入失败 | 导入失败 | 导入失败 | — | `imported MJCF option contains unsupported <flag>` |
| `src/mujoco_tyx/test_data/tendon/wrap.xml` | `0c7c4a678b8f` | 导入失败 | 导入失败 | 导入失败 | — | `MJCF body requires a nonempty name` |
| `src/phymeo/builders/panda_assets/panda.urdf` | `2b5bd00abb4b` | 读回 | 读回 | 读回 | 22 | `位置和速度有限` |
| `tests/reference_newton/robot/arm.mjcf.xml` | `b0d8d91cff2a` | 读回 | 读回 | 读回 | 3 | `位置和速度有限` |
| `tests/reference_newton/robot/arm.urdf` | `a909b3ff3d5a` | 读回 | 读回 | 读回 | 3 | `位置和速度有限` |
| `tests/reference_newton/robot/arm.usda` | `aa4238342a03` | 读回 | 读回 | 读回 | 3 | `位置和速度有限` |
| `unitree_h1/mjcf/h1.xml` | `b608eabdc060` | 读回 | 读回 | 读回 | 20 | `26Q/25V，脚踝位姿对照 MuJoCo C 4.1.0` |
| `universal_robots_ur10/usd/ur10_instanceable.usda` | `470e6d84248b` | 读回 | 读回 | 读回 | 8 | `13Q/12V，末端位姿及肩关节驱动已对照` |

¹ 按每个成功后端计数。tabletop 的数量仅来自原生 PhyCore CUDA。
