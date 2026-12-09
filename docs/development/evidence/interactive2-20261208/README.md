# Interactive2 CUDA 实测原始数据

下表保存三世界 Graph/direct 和单世界旧/新入口两组实验。解压后得到原始 JSON 或逐行 JSON，SHA-256 针对解压后的字节。逐步耗时、计数、原始适配器时间戳和失败记录遵循各自报告中的实验范围。

| 文件 | 原始字节 | 解压后 SHA-256 |
| --- | ---: | --- |
| [graph-bench01.json.gz](graph-bench01.json.gz) | 735028 | 722e53a7e306ae13a9ab15018ca0bfd332c5dcebcbb7cf407aab3b341be9b7ec |
| [graph-bench01.json.memory.jsonl.gz](graph-bench01.json.memory.jsonl.gz) | 13103 | 23ea60c7e2fa2667eb8bb7acc30f02de00e640c9454614ce8e71a0f3674ce870 |
| [graph-bench01.json.progress.jsonl.gz](graph-bench01.json.progress.jsonl.gz) | 232635 | 3530022a9b872f63cf0eb12ad2c2f6e376a2ac93b7539f62fb2928117fad037b |
| [legacy-memory01.json.gz](legacy-memory01.json.gz) | 9016 | 5fa2fb39a8bf48174f13756e01af840ead5ff01181068fae92760139b7c53d56 |
| [legacy-memory01.json.memory.jsonl.gz](legacy-memory01.json.memory.jsonl.gz) | 3604 | c5de783356099843bfce2db6244fc554da2022c56da62b42d89fa09cd8510561 |
| [public-memory01.json.gz](public-memory01.json.gz) | 9260 | dc26a0110002fb3871f0acc5bffb37290ce58bd7075ba85b7a02134adf1f4e33 |
| [public-memory01.json.memory.jsonl.gz](public-memory01.json.memory.jsonl.gz) | 3882 | c9dccc059e35cc75a83a78c184c5455f4d39ce5cfcbaa3fe4fde46ab8226b9c7 |

## 源码外示例、压布收敛与接口尾延迟

下表的原始字节包含三个求解实例各自的 1000 步最终状态、分步刚体质量、同次压布收敛数据及单世界旧新 API 的五轮计时。带 .gz 后缀的哈希按解压后的字节计算。

| 文件 | 原始字节 | SHA-256 |
| --- | ---: | --- |
| [pack-bench01.json.gz](pack-bench01.json.gz) | 394358 | 4db64ed24369f69438c57db84925f3182951a26d92b49fe33ce00c7a271ecd8e |
| [pack-bench01.progress.jsonl.gz](pack-bench01.progress.jsonl.gz) | 192760 | 32374de4798acb3dace03c5da3fd0f30c9aa52743b0f57222743d6f1ea6f2939 |
| [cloth-v21.log.gz](cloth-v21.log.gz) | 6013 | c0ea8e4bbade6fbe112965887fd8b881aeae3897ae7e338f13ddf2fb71ed0435 |
| [wheel-host.json](wheel-host.json) | 770 | 97ef2866d5b8614e56c82f655fe1265d13ce2ca1555949c9b26d540ee84a4c3c |
| [wheel-host-batch.json](wheel-host-batch.json) | 787 | b262920fd74671606cc220fe99689c371eade9182832ddb7fad452fafb26a5cc |
| [wheel-body.json](wheel-body.json) | 872 | 2257ca1afac7cd0ed0a7708b48f7adcb9f9e5d22aae45f39f62884c2d7932522 |
| [wheel-cuda.json](wheel-cuda.json) | 3908 | 493ff6f881e1bd600728f15bf72132605e8d15a525765b75d0118588416c4266 |

## 整组测试

两份 JUnit 报告来自同一产品源码。第二份只运行第一份因缺少 USD 依赖而跳过的五例。

| 文件 | 原始字节 | 解压后 SHA-256 |
| --- | ---: | --- |
| [final-sim01.xml.gz](final-sim01.xml.gz) | 105654 | 84acb650f139a8439fd59eb0968bab176ec6b94641a90a0a5abdd21c08522e5f |
| [usd-five.xml.gz](usd-five.xml.gz) | 990 | 12a7d493ccd18ba04fe409e0d6da9949b87cba74e5ef7d368cbe2db6cde20a41 |
