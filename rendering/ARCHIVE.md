# 历史渲染数据

第四阶段把未被示例、文档或查看器直接引用的 11 张中间图片和 1 段视频移出当前树。
两份清单以归档批次命名。全部 71 个文件的 Git 对象已逐一核对，可从两个仓库共有的提交 `39258056c39e2b88e05e6d2eaa08a5a8678412e0` 恢复。
如需复核，在独立目录导出[这批文件](archive-07e1af94.txt)列出的单个资源。

```console
git archive --format=zip --output=intermediate.zip 39258056 rendering/results/r1/anchors-1.png
```

日常浏览保留对照图片、影片、测量摘要和查看器。完整复核历史结果时，可从同一提交取回[归档清单](archive-6263b882.txt)中的 57 份 NPZ 数组、G5 验收 wheel 和渐进渲染房间标定 ZIP。旧 wheel 只用于复核当时的构建。

在包含上述提交的完整仓库根目录执行以下命令。先保存同名本地文件，恢复会覆盖清单中的路径。命令只更新工作区，不切换分支，不暂存文件。

```console
git restore --source=39258056c39e2b88e05e6d2eaa08a5a8678412e0 --worktree --pathspec-from-file=rendering/archive-6263b882.txt
```

只需一个文件时，把 `--pathspec-from-file=rendering/archive-6263b882.txt` 换成 `--` 和清单中的单个路径。恢复后的文件由根目录的忽略规则排除。浅克隆或下载的源码压缩包可能没有该提交，需要从含原始历史的仓库取回。

新增实验产物默认写到根目录的 `artifacts/` 下。项目示例直接读取的资产、回归基准和原始测量结果应分别审核。只有保留了来源、版本和取回方法的历史产物才适合移出当前文件树。
