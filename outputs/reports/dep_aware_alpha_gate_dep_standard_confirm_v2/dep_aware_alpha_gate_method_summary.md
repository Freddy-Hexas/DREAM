# DEP-aware Alpha 与 Consensus Functional Clusters 实验汇总

## 目标

在已有 `weighted-offset source ensemble + functional cluster residual` 的基础上，验证两个增量假设：

1. 用多次 subject-wise 子采样得到更稳定的 Consensus Functional Clusters。
2. 用 MODMA soft-gate 的疾病倾向分数，为不同 subject 动态调整功能连接残差分支的 alpha。

## Consensus Functional Clusters

- 脚本：`SEED_train/scripts/run_functional_cluster_expert.py`
- 新参数：`--cluster-mode consensus`
- 输出：`SEED_train/outputs/predictions_functional_cluster_expert_consensus_top3_v1.npz`
- 方法：每个训练 split 内部用多 seed、多 subject-fold 子采样生成通道共聚类矩阵，再聚成固定 atlas；验证和测试数据不参与 atlas 构造。
- 结果：standalone public-like proxy accuracy = 0.7542，HC = 0.7812，DEP = 0.7000。
- 结论：相对旧功能簇 top3 分支，DEP 有小幅改善，但作为最终 residual branch 不如旧标准功能簇稳定。

## DEP-aware Alpha Gate

- 脚本：`SEED_train/scripts/run_dep_aware_alpha_gate.py`
- 最终输出：
  - `SEED_train/outputs/predictions_dep_aware_alpha_gate_dep_standard_confirm_v2.npz`
  - `SEED_train/outputs/dep_aware_alpha_gate_dep_standard_confirm_v2/public_test_submission_dep_aware_alpha_gate_dep_standard_confirm_v2_top4.xlsx`
  - `SEED_train/outputs/dep_aware_alpha_gate_dep_standard_confirm_v2/public_test_prediction_details_dep_aware_alpha_gate_dep_standard_confirm_v2_top4.xlsx`

最终规则：

```text
base = predictions_weighted_offset_source_ensemble_main_w0134.npz
residual = predictions_functional_cluster_expert_focused_top3_v1.npz
disease_score = predictions_modma_softgate.npz

if disease_score < 0.35:
    alpha = 0.50
else:
    alpha = 0.20

final_score = rank_by_subject((1 - alpha) * base_score + alpha * residual_score)
```

## 验证结果

| 方法 | proxy accuracy | HC | DEP | 备注 |
|---|---:|---:|---:|---|
| 原全局 alpha=0.35 | 0.8250 | 0.8625 | 0.7500 | 上一版最终方案 |
| 宽搜索 DEP-aware selector | 0.8208 | 0.8625 | 0.7375 | 候选集偏大，选择噪声较高 |
| 窄确认 nested selector | 0.8250 | 0.8625 | 0.7500 | 12/15 folds 选择 DEP split |
| 最终频繁 DEP split 规则 | 0.8292 | 0.8688 | 0.7500 | 用于 public 提交 |
| Consensus-only alpha gate | 0.8208 | 0.8563 | 0.7500 | 未进入最终提交 |

## 稳定性检查

- DEP threshold 从 0.20 到 0.60，固定 `alpha_low=0.50, alpha_high=0.20` 时 accuracy 都是 0.8292。
- `alpha_low=0.50` 且 `alpha_high` 在 0.20 到 0.35 时 accuracy 都是 0.8292。
- 新提交相对原全局 alpha 提交只改变 4 行：P_test6 的 trial 2/4，P_test9 的 trial 2/8。
- 提交文件已验证：80 行，总 positive = 40，总 neutral = 40，每个 P_test 用户正好 4 个 positive。

## 结论

本轮没有找到比 0.8250 更高的严格 nested selector 均值；因此保守估计仍按 0.8250 记录。实际用于提交的稳定频繁规则在 OOF proxy 上达到 0.8292，并且阈值和 alpha 附近存在平台，不像单点调参。
