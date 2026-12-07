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
