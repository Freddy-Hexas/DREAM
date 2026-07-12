# DREAM：基于混合专家的跨被试脑电情绪识别

本仓库整理自最终参赛报告 `docs/report/报告提交.pdf`，用于复现和说明第十一届全国大学生生物医学工程创新设计竞赛赛题四“基于脑电数据的情绪识别算法”的最终方案。仓库中包含报告实际用到的方法代码、赛事方数据集、关键中间预测、实验结果和最终提交文件。

重要说明：SEED 和 MODMA 原始数据集没有移入本仓库；`data/competition/` 中仅包含赛事方数据集。报告中的 0.8333 是在赛题训练集上得到的历史 full-proxy descriptive 分数：其频繁配置由各 fold 选择结果汇总后又重放到完整有标签 proxy，因此既不是严格 nested-CV 基线，也不是官方隐藏测试集分数。严格验证审计见 `docs/strict_validation_audit.md`。

## 仓库结构

```text
DREAM/
  configs/                 路径配置示例
  data/competition/         赛事方训练集、公开测试集、模板和说明文档
  docs/figures/             最终报告使用的图
  docs/method/              功能连接、边界重排等关键方法记录
  docs/report/              最终报告 PDF 和提取文本
  scripts/                  训练、验证、融合和提交生成脚本
  seed_transfer/            数据读取、特征、模型和路径工具
  outputs/                  关键预测缓存、结果报告和最终提交文件
  requirements.txt          Python 依赖
```

## 数据说明

已移入的数据：

- `data/competition/训练集/正常人/`：40 个健康对照组 `HC*timedata.mat`。
- `data/competition/训练集/抑郁症患者/`：20 个抑郁相关组 `DEP*timedata.mat`。
- `data/competition/公开测试集/`：10 个 `P_test*.mat`。
- `data/competition/测试结果模板.xlsx` 和 `data/competition/数据集说明文档f.pdf`。

未移入的数据：

- SEED 情绪脑电数据集：用于提供外部情绪脑电先验。
- MODMA 疾病相关脑电数据集：用于提供 HC/MDD 疾病状态先验。

若需要完整重训，请将外部数据自行放到 `data/SEED_EEG/` 与 `data/MODMA/`，或在脚本中通过 `--seed-root`、`--modma-root` 指定路径。

## 方法概述

最终方案把任务建模为跨被试、疾病状态敏感、用户内受约束排序问题，而不是普通独立二分类。流程包括：

1. 将脑电统一整理为 30 通道、10 秒片段。
2. 提取频带能量、差分熵相关特征、Hjorth 参数、线长、左右半球不对称、额叶-后部差异和通道相关结构。
3. 构建多源专家：时空波形专家、统计特征专家、疾病状态感知专家、视频刺激原型专家。
4. 用共识功能聚类提取功能连接残差，补充通道协同信息。
5. 根据疾病状态倾向调节基础融合分数与功能连接残差的权重。
6. 对每个测试用户内部 8 个片段排序，保证输出 4 个积极情绪和 4 个中性情绪。
7. 只在第 4/第 5 位边界进行有限重排，降低过拟合风险。

## 关键代码地图

数据读取与特征：

- `seed_transfer/contest_data.py`：赛事训练集和公开测试集读取。
- `seed_transfer/raw_trials.py`：30 通道、10 秒 raw trial cache 构建。
- `seed_transfer/features.py`：频带、统计和空间特征。
- `seed_transfer/connectivity.py`：通道相关和功能连接工具。
- `seed_transfer/seed_data.py`、`seed_transfer/modma_data.py`：SEED/MODMA 外部数据读取接口。

专家与融合脚本：

- `scripts/run_eegnet_domain_adapt.py`：EEGNet-CORAL/MMD 时空波形专家。
- `scripts/run_supcon_mlp_experiment.py`：监督对比统计特征专家。
- `scripts/run_modma_softgate.py`：MODMA 疾病状态感知专家。
- `scripts/run_disease_aware_ensemble.py`：疾病状态感知基础融合。
- `scripts/run_video_prototype_offset_experiment.py`：视频刺激原型专家。
- `scripts/run_functional_cluster_expert.py`：共识功能聚类与功能连接残差。
- `scripts/run_dep_aware_alpha_gate.py`：疾病状态感知残差融合。
- `scripts/run_boundary_window_reranker.py`：第 4/第 5 位边界重排。

## 历史报告结果（legacy/descriptive）

报告采用的阶段式消融结果如下。表中数值保留用于复现历史报告，不应用作新实验的 strict A0：

| 阶段 | 总体准确率 | HC | DEP |
|---|---:|---:|---:|
| 基础多源加权融合 | 0.8125 | 0.8562 | 0.7250 |
| 加入共识功能聚类 | 0.8250 | 0.8625 | 0.7500 |
| 加入疾病状态感知融合 | 0.8292 | 0.8688 | 0.7500 |
| 加入第 4/第 5 位边界重排 | 0.8333 | 0.8750 | 0.7500 |

历史最终采用文件（保留且不会被 strict runner 覆盖）：

```text
outputs/final/public_test_submission_boundary_window_reranker_depgate_pair45_std_confirm_v1_top4.xlsx
outputs/final/public_test_prediction_details_boundary_window_reranker_depgate_pair45_std_confirm_v1_top4.xlsx
outputs/final/boundary_window_reranker_depgate_pair45_std_confirm_v1_summary.json
```

最终提交文件已满足每个 `P_test` 用户 4 个 positive、4 个 neutral 的格式约束。

## 快速验证

安装依赖：

```powershell
python -m pip install -r requirements.txt
```

验证最终提交格式：

```powershell
python - <<'PY'
import pandas as pd
path = "outputs/final/public_test_submission_boundary_window_reranker_depgate_pair45_std_confirm_v1_top4.xlsx"
df = pd.read_excel(path)
print(df.shape)
print(df.groupby("user_id")["Emotion_label"].sum())
assert len(df) == 80
assert set(df.columns) == {"user_id", "trial_id", "Emotion_label"}
assert (df.groupby("user_id")["Emotion_label"].sum() == 4).all()
PY
```

PowerShell 不支持 Bash 风格 heredoc 时，可用：

```powershell
python -c "import pandas as pd; p='outputs/final/public_test_submission_boundary_window_reranker_depgate_pair45_std_confirm_v1_top4.xlsx'; df=pd.read_excel(p); print(df.shape); print(df.groupby('user_id')['Emotion_label'].sum()); assert len(df)==80; assert set(df.columns)=={'user_id','trial_id','Emotion_label'}; assert (df.groupby('user_id')['Emotion_label'].sum()==4).all()"
```

## 复现顺序

如果只想从已保留的轻量预测缓存重新生成最终融合和提交，可从 `outputs/predictions_*.npz` 开始运行后几步。完整重训则需要 SEED、MODMA 和赛事数据。

基础分支示例：

```powershell
python scripts/build_raw_trial_cache.py
python scripts/optimize_sklearn.py
python scripts/run_eegnet_pretrain_finetune.py
python scripts/run_eegnet_domain_adapt.py --domain-loss coral
python scripts/run_modma_softgate.py --modma-root data/MODMA
python scripts/run_disease_aware_ensemble.py
python scripts/run_supcon_mlp_experiment.py --tag main_h96 --hidden-dim 96 --embed-dim 24 --epochs 100 --patience 18
python scripts/run_video_prototype_offset_experiment.py --tag main_proto --offsets 1,3,4 --public-offset-weights 0.4,0.4,0.2
```

报告最终链路：

```powershell
python scripts/run_weighted_offset_source_ensemble.py --tag main_w0134 --offsets 1,3,4 --offset-weights 0.4,0.4,0.2
python scripts/run_functional_cluster_expert.py --tag focused_top3_v1 --cluster-ks 3,4,5 --band-groups abg,bg --feature-types graph_summary --norm-modes subject_center --models logreg_c0.03,logreg_c0.1,hgb --top-n-configs 3
python scripts/run_dep_aware_alpha_gate.py --tag dep_standard_confirm_v2 --base-source predictions_weighted_offset_source_ensemble_main_w0134.npz --branches standard=predictions_functional_cluster_expert_focused_top3_v1.npz --disease-source predictions_modma_softgate.npz --alpha-grid 0.2,0.35,0.5 --dep-thresholds 0.35 --disagree-thresholds 0.25
python scripts/run_boundary_window_reranker.py --tag depgate_pair45_std_confirm_v1 --base-source predictions_dep_aware_alpha_gate_dep_standard_confirm_v2.npz --candidate-sources std_fc=predictions_functional_cluster_expert_focused_top3_v1.npz --windows pair45 --alphas 0.5 --margins 0.1
```

## 文件取舍说明

保留：

- 最终报告 PDF、报告图和方法记录。
- 赛事方数据集。
- 最终报告涉及的训练/推理/融合脚本。
- 关键轻量预测缓存与结果报告。
- 最终提交文件和预测明细。

未保留：

- SEED/MODMA 原始数据集。
- 大型 raw trial cache、SEED/MODMA 预处理缓存和临时实验缓存。
- Python `__pycache__`、旧报告草稿、PPT、非最终提交素材。
