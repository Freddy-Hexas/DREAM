# Functional Connectivity Cluster Expert Summary

## 目标

原先按固定物理脑区训练 region expert 效果不稳定。本实验改为数据驱动方式：不看通道物理距离，而是根据 EEG 通道之间的功能相关性聚类，再训练 functional-cluster expert，并检查它是否能补充当前最终融合模型。

## 核心方法

1. 对每个 10 秒 trial 的 30 通道 EEG 分频带滤波。
2. 在 delta/theta/alpha/beta/gamma 频带内计算通道两两 Pearson correlation，并做 Fisher-z 变换。
3. 在每个 subject-wise fold 中，只用训练被试估计通道连接矩阵，避免验证被试泄漏。
4. 通道聚类不按物理位置，而按功能连接图：
   - 连接强度：`mean(abs(corr))`
   - 情绪差异：`abs(mean(corr_positive) - mean(corr_neutral))`
   - 聚类 affinity：`0.55 * strength + 0.45 * emotion_delta`
5. 训练 cluster expert：
   - 最终稳定配置为 `k=4`
   - 频带组为 beta/gamma
   - 特征为 cluster graph connectivity + cluster summary feature
   - 模型为低容量 logistic regression
6. 使用 subject-wise nested validation 选择 expert 配置，不使用公开测试反馈。
7. 将 functional-cluster expert 与当前 final proxy 输出做二级 alpha 融合。

## 关键文件

脚本：

```text
SEED_train/scripts/run_functional_cluster_expert.py
```

功能聚类分支输出：

```text
SEED_train/outputs/predictions_functional_cluster_expert_focused_top3_v1.npz
```

二级 nested alpha 融合输出：

```text
SEED_train/outputs/predictions_functional_cluster_blend_alpha_nested.npz
```

提交文件：

```text
SEED_train/outputs/functional_cluster_blend_alpha_nested/public_test_submission_functional_cluster_blend_alpha_nested_top4.xlsx
```

## 主要结果

当前原始最终模型：

| Model | Accuracy | HC | DEP |
|---|---:|---:|---:|
| weighted-offset source ensemble main_w0134 | 0.8125 | 0.8563 | 0.7250 |

functional-cluster expert 单独表现：

| Branch | Accuracy | HC | DEP |
|---|---:|---:|---:|
| focused_v1 top1 | 0.7542 | 0.8000 | 0.6625 |
| focused_top3_v1 | 0.7500 | 0.7812 | 0.6875 |

与当前 final 二级融合后：

| Fusion | Accuracy | HC | DEP |
|---|---:|---:|---:|
| nested alpha selection | 0.8250 | 0.8625 | 0.7500 |

alpha 选择稳定性：

```text
alpha candidates = 0, 0.05, ..., 0.50
selected alpha ~= 0.35 in 14 / 15 subject-wise folds

conservative candidates = 0, 0.35
selected alpha = 0.35 in 15 / 15 subject-wise folds
```

三 seed 结果：

| Seed | Accuracy | HC | DEP |
|---|---:|---:|---:|
| 2026 | 0.8250 | 0.8625 | 0.7500 |
| 2031 | 0.8167 | 0.8500 | 0.7500 |
| 2042 | 0.8250 | 0.8625 | 0.7500 |
| mean-rank | 0.8250 | 0.8625 | 0.7500 |

## 解释

functional-cluster expert 单独并不强，不能替代现有 final ensemble。但它在 DEP 上提供了互补排序信号。与 final proxy 输出做 subject-wise rank 融合后，主要提升来自 DEP：

```text
DEP: 0.7250 -> 0.7500
Overall: 0.8125 -> 0.8250
```

这个结果比把 functional-cluster expert 直接加入 5 源 weighted ensemble 更可靠，因为 5 源组合的 nested selection 大多数 fold 仍选择原四源组合；真正有增益的是固定结构的二级 rank-alpha 融合。

## 防过拟合控制

- 通道聚类只在每个 fold 的训练被试上拟合。
- expert 配置由 inner subject-wise OOF 选择。
- final 报告采用三 seed subject-wise folds。
- alpha 选择在每个 outer fold 的训练被试上完成，再评估验证被试。
- 额外用 `{0, 0.35}` 两候选 alpha 网格复核，仍稳定选择 0.35。

## 结论

该思路可保留，但定位应是：

```text
functional connectivity residual branch
```

它不是新的主模型，而是对当前 final ensemble 的 DEP 排序残差进行补充。
