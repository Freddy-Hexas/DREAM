# Neural Dynamic Gate 实验汇总

## 目标

验证是否可以用神经网络动态学习 alpha 或 4/5 边界交换规则，替代手工 DEP-aware alpha 与固定 pair45 boundary rule。

## 实验设置

所有实验都使用 subject-wise nested validation：

- 外层：3 个 seed，每个 seed 5 折 subject split
- 内层：3 折 subject split 选择模型配置
- 输入特征：只使用低维 video-level 分数和不确定性特征，不使用原始 EEG
- 训练目标：
  - alpha gate：subject 内 pairwise ranking loss
  - swap gate：第 4/5 名是否交换的二分类

## 尝试的方法

| 方法 | 说明 |
|---|---|
| neural alpha logistic | 线性 gate 学习 `alpha = alpha_max * sigmoid(w x)` |
| neural alpha tiny MLP | 4/8 hidden units 的小 MLP gate |
| neural boundary swap logistic | 线性模型判断 4/5 是否交换 |
| neural boundary swap tiny MLP | 4/8 hidden units 的小 MLP 判断 4/5 是否交换 |

## 结果

| 方法 | nested accuracy | HC | DEP | in-sample / full-train | 结论 |
|---|---:|---:|---:|---:|---|
| 当前规则方案：DEP-aware + pair45 fixed | 0.8292 | 0.8688 | 0.7500 | 0.8333 | 保留 |
| tiny neural alpha gate | 0.8083 | 0.8438 | 0.7375 | 0.8292 | 不采用 |
| tiny neural swap gate | 0.8125 | 0.8375 | 0.7625 | 0.8417 | 明显过拟合，不采用 |
| linear neural alpha gate | 0.8083 | 0.8500 | 0.7250 | 0.8125 | 不采用 |
| linear neural swap gate | 0.7875 | 0.8125 | 0.7375 | 0.8208 | 不采用 |

## 诊断

- 神经 swap gate 的 full-train 指标可以到 0.8417，但 nested 只有 0.8125，说明它学到了训练 subject 的偶然边界，而不是稳定规则。
- 线性版本更保守，但没有恢复性能，说明问题不只是 MLP 容量太大。
- 4/5 swap 正例只有 7/60 个 subject，监督信号太稀疏；神经模型比手工 margin rule 更容易错换。
- alpha gate 用 pairwise ranking loss 后仍会扰动整组 8 个 trial 的排序，反而破坏已有 base 的稳定 Top-4 边界。

## 结论

神经动态门控不如当前规则型方案。最终仍建议使用：

```text
DEP-aware alpha gate
+ pair45 boundary fixed rule
```

最终提交文件仍为：

```text
SEED_train/outputs/boundary_window_reranker_depgate_pair45_std_confirm_v1/public_test_submission_boundary_window_reranker_depgate_pair45_std_confirm_v1_top4.xlsx
```
