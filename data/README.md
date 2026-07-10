# 数据目录说明

本目录只随仓库保留赛事方数据集：

- `competition/训练集/正常人/`：HC 组训练数据，40 个 `*timedata.mat` 文件。
- `competition/训练集/抑郁症患者/`：DEP 组训练数据，20 个 `*timedata.mat` 文件。
- `competition/公开测试集/`：10 个公开测试用户 `P_test1.mat` 至 `P_test10.mat`。
- `competition/测试结果模板.xlsx`：赛事提交模板。
- `competition/数据集说明文档f.pdf`：赛事数据说明文档。

SEED 与 MODMA 原始数据集没有移入本仓库。若需要完整重训，请自行放置：

- `data/SEED_EEG/`
- `data/MODMA/`
