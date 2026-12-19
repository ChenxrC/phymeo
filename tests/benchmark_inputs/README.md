# 回归测试输入

这些文件为碰撞案例、Newton 对照和接触审计脚本提供固定输入。运行相关脚本时请保留文件名和原始字节，协议会核对关联数据的摘要。标为 results 的文件是后续校验读取的参考值。新生成的测试输出请写入本地 artifacts 目录。

从仓库根目录运行有关测试。

~~~sh
python -m pytest tests/collision/test_collision_capabilities.py
~~~
