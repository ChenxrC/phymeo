# 安装与检查

在仓库根目录使用 Python 3.11 或更新的版本。建议在独立虚拟环境安装。基本 CPU 场景只需要核心依赖。

~~~sh
python -m pip install -e .
python examples/falling_spheres.py
~~~

需要运行回归测试时，用 uv 创建锁定环境。

~~~sh
uv sync --locked --group dev
uv run --no-sync python tools/test.py smoke
~~~

也可以在已激活的虚拟环境中使用 pip。

~~~sh
python -m pip install --require-hashes -r requirements/dev.lock
python -m pip install --no-deps --no-build-isolation -e .
python tools/test.py smoke
~~~

## 选择后端

| 目标 | 配置与用法 |
| --- | --- |
| CPU 机械臂与粒子 | [求解器示例](host-solvers.md) |
| PhyCore | [运行时、载荷和步进](phycore-runtime.md) |
| TYX 计算后端 | 根据运行环境选择 [TYX 依赖](../../requirements/tyx.txt)、[CUDA 锁定依赖](../../requirements/tyx-cuda.lock) 或 [MUSA 依赖](../../requirements/tyx-musa.txt) |
| MuJoCo-TYX | [求解内核与安装](external-mujoco-tyx.md) |
| 原生 Vulkan | [独立渲染包和本机构建](../../rendering/docs/quickstart-zh.md) |

需要通过 git+ssh 安装私有仓库时，请先确认本机 Git 已获得读取权限。不同后端可能要求不同的 TYX 版本，按对应示例的依赖文件创建独立环境。安装后运行 python -m pip check。

[选择测试套件](../../tests/README.md) · [数值验证](../../tests/numerical.md)
