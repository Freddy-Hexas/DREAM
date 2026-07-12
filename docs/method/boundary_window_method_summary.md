# Boundary-only 4/5 Reranking 实验汇总

## 目标

只处理每个用户 Top-4 决策边界附近的 trial，避免重新排序已经稳定的 Top-2 和 Bottom-2。

本轮以 `predictions_dep_aware_alpha_gate_dep_standard_confirm_v2.npz` 作为 base，只在 rank 4 / rank 5 之间做极少量交换。

## 最终规则

```text
base = DEP-aware alpha gate score
candidate = standard functional cluster residual score

对每个 subject:
    找到 base 排名第 4 和第 5 的两个 trial
    local_score = 0.5 * base_score + 0.5 * candidate_score
    只有当 local_score 的窗口跨度 >= 0.1 时，才允许按 local_score 交换第 4/5 名
    其余 trial 排序不变
```

## 结果

| 方法 | proxy accuracy | HC | DEP | 备注 |
|---|---:|---:|---:|---|
| DEP-aware alpha gate | 0.8292 | 0.8688 | 0.7500 | 上一版 base |
| pair45 fixed boundary rule | 0.8333 | 0.8750 | 0.7500 | legacy/descriptive frequent-config full-proxy |
| pair45 nested selector | 0.8292 | 0.8688 | 0.7500 | fold-wise selector；上游 base 仍含 full-proxy provenance，不能作为新 strict A0 |
| pair-swap classifier | 0.8292 | 0.8688 | 0.7500 | 低容量模型学到不交换 |

## 诊断

- 4/5 pair-swap classifier 发现 60 个训练 subject 中只有 7 个 subject 的第 5 名确实应该替换第 4 名，正例太少。
- 低容量逻辑回归在 nested validation 中最稳定策略是“不交换”，所以没有采用。
- 固定 pair45 规则只改变训练 OOF 中 4 行：
  - DEP1015：一次错误交换
  - HC1048：一次正确交换
  - 净增 2 行正确，因此 accuracy 从 0.8292 到 0.8333。
- 窗口一旦扩大到 rank 3-6，accuracy 明显下降，说明只能动 4/5 边界，不能做宽窗口重排。

## 输出

- 预测文件：`SEED_train/outputs/predictions_boundary_window_reranker_depgate_pair45_std_confirm_v1.npz`
- 提交文件：`SEED_train/outputs/boundary_window_reranker_depgate_pair45_std_confirm_v1/public_test_submission_boundary_window_reranker_depgate_pair45_std_confirm_v1_top4.xlsx`
- 细节文件：`SEED_train/outputs/boundary_window_reranker_depgate_pair45_std_confirm_v1/public_test_prediction_details_boundary_window_reranker_depgate_pair45_std_confirm_v1_top4.xlsx`

提交文件已验证：80 行，总 positive = 40，总 neutral = 40，每个 P_test 用户正好 4 个 positive。

相对 DEP-aware alpha gate public 提交，只改变：

| user_id | trial_id | old_label | new_label |
|---|---:|---:|---:|
| P_test6 | 2 | 0 | 1 |
| P_test6 | 4 | 1 | 0 |

## 结论

Boundary-only 方法得到的历史最高分 0.8333 是 frequent-config full-proxy descriptive 结果，不是 OOF。它的优势来自极少量边界交换，不是大规模重排。fold-wise selector 为 0.8292，但其输入 base 读取了上游 artifact 的非 nested `proxy_oof`，因此同样不能升级为新的 strict A0；严格基线必须由新 pipeline 重算。
