# DREAM 后续优化 PRD：面向隐藏测试集 ACC 的实验路线

版本：v1.0  
日期：2026-07-10  
范围：只规划优化与实验，不包含代码实现。  
核心约束：只能在赛事方已给出的完整数据集上做本地验证；公开测试集和隐藏测试集没有真实标签，无法直接知道正确或错误。

> 验证口径修正（2026-07-11）：下文 `0.8333` 是历史 frequent-config full-proxy descriptive 分数，不是严格 nested-CV A0。新的 A0 必须按 `docs/strict_validation_audit.md` 重算；本旧路线中的所有提升目标均应相对重算后的 A0，而不是相对 `0.8333`。

## 1. 背景与核心判断

历史最终报告方案记录了以下本地 public-like subject-wise proxy 结果：

| 阶段 | Overall ACC | HC ACC | DEP ACC |
|---|---:|---:|---:|
| 基础多源融合 | 0.8125 | 0.8562 | 0.7250 |
| 加入共识功能聚类 | 0.8250 | 0.8625 | 0.7500 |
| 加入疾病状态感知融合 | 0.8292 | 0.8688 | 0.7500 |
| 加入第 4/第 5 位边界重排 | 0.8333 | 0.8750 | 0.7500 |

这说明现有后处理和手工专家已经能带来小幅增益，但主要瓶颈仍然是：

- 原始 EEG 表征能力不足。
- 跨被试泛化不足。
- 训练目标与最终 4 positive / 4 neutral 的 Top-4 指标不完全一致。
- DEP 组仍明显弱于 HC 组。

因此后续优化的主方向不应继续堆解释模块、手工边界规则或高度相关专家，而应转向：

```text
更强 backbone
+ 被试级对齐
+ 用户内排序损失
+ 跨被试/跨数据集预训练
+ 稳健 OOF stacking
```

## 2. 目标

### 2.1 产品目标

建立一套以隐藏测试集 ACC 为唯一最终目标的实验路线，输出更可信的最终提交候选。

由于隐藏测试集不可见，本 PRD 的实际可执行目标是：

- 在赛事训练集上构建更稳健的 subject-wise public-like 验证协议。
- 通过多随机种子、嵌套验证和 OOF 融合降低对单次划分的过拟合。
- 只保留能稳定提升 proxy 指标且不显著伤害 DEP 组的模块。
- 对公开测试集只生成提交与无标签诊断，不把它当成可监督验证集。

### 2.2 指标目标

硬性目标：

- 最终提交文件每个 `P_test` 用户必须正好 4 个 positive、4 个 neutral。
- 任何模型选择不得使用公开测试或隐藏测试真实标签。
- 不允许同一被试同时出现在训练折和验证折。

期望目标（严格 A0 重算后）：

- strict single-offset public-matched 平均 ACC 高于新重算的 A0。
- 5 个随机种子中至少 3 个种子较 A0 baseline 提升。
- DEP ACC 不低于严格 A0 的 DEP ACC，优先追求 DEP 提升。
- 新模块的平均提升优先于单次最高分。

建议保留门槛：

| 条件 | 保留模块 |
|---|---|
| mean ACC 提升 > 0 且 5 个种子中 >=3 个提升 | 可保留观察 |
| mean ACC 提升 >= 0.005 且 DEP 不下降 | 推荐保留 |
| mean ACC 提升 >= 0.01 且标准差下降 | 强推荐进入候选 |
| 只在单个 seed 或单个 fold 提升 | 不保留为主线 |

## 3. 数据与验证约束

### 3.1 可用数据

已可用且可计算标签指标：

- 赛事训练集：HC 40 人，DEP 20 人，每人 positive / neutral 各 4 段 50 秒视频。

已可用但不可计算标签指标：

- 赛事公开测试集：10 个 `P_test` 用户，每人 8 个 10 秒片段，无标签。

不可用：

- 隐藏测试集真实标签。
- 官方私有测试集逐样本正确/错误结果。

可选外部数据，仅用于预训练或辅助建模：

- SEED。
- MODMA。
- FACED，建议作为后续新增外部情绪 EEG 数据。

### 3.2 验证协议

必须采用被试级划分：

```text
subject-wise outer CV
  train subjects -> 训练模型、标准化参数、超参选择
  validation subjects -> 只做评估
```

推荐协议：

- 5-fold subject-wise CV。
- 5 个随机种子：例如 2026、2031、2042、2053、2067。
- HC/DEP 分层分配，尽量保持每折组别比例稳定。
- 每个验证 subject 按用户内 Top-4 产生最终标签。
- 报告 mean、std、min、HC、DEP、per-subject 分布。

public-like 构造：

- 训练集每段视频为 50 秒，可切成 5 个 10 秒 offset。
- 公开测试每段只有 10 秒，因此验证时应模拟 10 秒片段，而不是只看完整 50 秒聚合。
- 可测试 offset 策略：`[1,3,4]`、`[0,1,3,4]`、`[0,1,2,3,4]`。
- offset 权重必须只在训练折或 inner validation 中选择。

### 3.3 禁止事项

- 不得随机切分 trial 导致同一 subject 泄漏。
- 不得用公开测试反馈训练模型。
- 不得把公开测试预测分布调到某个期望标签顺序，除非该规则由训练验证确定。
- 不得把隐藏测试不可见指标写成已验证结果。

## 4. 用户内排序目标

比赛最终指标等价于：每名用户 8 个片段中，真实 positive 是否进入 Top-4。

当前片段级二分类目标与最终 Top-4 ACC 不完全一致。后续主模型必须增加用户内 pairwise rank loss：

```text
L_rank = mean_{p in P_u, n in N_u} softplus(s_n - s_p)
L = L_CE + lambda_r * L_rank
```

探索范围：

| 参数 | 候选 |
|---|---|
| `lambda_r` | 0、0.1、0.25、0.5、1.0 |
| rank pair 范围 | 用户内全 4x4、只使用边界 hard pairs |
| rank 输入 | logit、rank-normalized score、temperature-scaled logit |

判定标准：

- 优先看用户内 Top-4 ACC，而不是普通 AUC 或片段阈值 ACC。
- 如果 rank loss 提升 Top-4 但降低 calibration，可接受。
- 如果 rank loss 只提升 HC 但 DEP 下降超过 0.01，不作为主线。

## 5. 方案路线

### Phase 0：冻结 A0 baseline

目的：建立不可变对照组。

A0 定义：

- 当前报告最终方案。
- public-like proxy ACC = 0.8333。
- HC = 0.8750。
- DEP = 0.7500。

交付物：

- baseline OOF prediction。
- 每折、每 seed、每 subject 结果。
- 统一评估脚本和指标表。

完成条件：

- 能在不改模型的情况下重复读出 A0 指标。
- 所有后续实验都与 A0 同协议比较。

### Phase 1：低成本高优先级优化

#### A1：被试级 Shrinkage Euclidean Alignment

假设：

跨被试协方差差异是主要噪声源。EA 可降低训练/测试 subject 分布差异。

设计：

- 对每个 subject 的全部 trial 估计平均协方差。
- 使用 shrinkage：`R = (1-rho)R + rho I`。
- 对所有 trial 做 `R^{-1/2} X`。
- 训练 subject 独立计算；公开测试 subject 可用该用户 8 个无标签片段计算，前提是规则允许使用同用户无标签统计量。

探索：

| 参数 | 候选 |
|---|---|
| `rho` | 0、0.01、0.05、0.1、0.2 |
| 数据输入 | raw、bandpass raw、downsample raw |
| 使用位置 | raw backbone 前、Riemannian 前、统计特征前 |

成功标准：

- mean ACC 提升。
- DEP ACC 不下降。
- 对至少 3/5 seeds 有提升。

#### A2：FMENet 风格 backbone 替换 EEGNet

假设：

当前 EEGNet 时空专家容量和空间建模不足。ESM + MTC 更适合 30 通道、10 秒 EEG 的跨被试表征。

架构：

```text
30 x T EEG
-> optional EA
-> ESM spatial aggregation: 30 channels -> O latent sources
-> MTC dilated temporal blocks
-> temporal attention pooling
-> shared embedding
-> positive/neutral head
```

ESM 搜索：

| 参数 | 候选 |
|---|---|
| latent sources O | 6、8 |
| Fourier harmonics | 4、8、12 |
| spatial embedding dim | 64、128 |
| dropout | 0.3、0.4、0.5 |

MTC 搜索：

| 参数 | 候选 |
|---|---|
| dilations | `[1,2,4,8]`、`[1,2,4,8,16]` |
| channels | 32、48、64 |
| blocks | 2、3、4 |
| pooling | mean、attention、mean+attention |

采样率搜索：

- 250 Hz：30 x 2500。
- 125 Hz：30 x 1250。
- 100 Hz：30 x 1000。

成功标准：

- A2 单模型 public-like proxy 优于 EEGNet-CORAL 分支。
- 与统计/Riemannian 融合后能提升 overall 或 DEP。
- 参数规模不过大，训练方差可控。

#### A3：FMENet + 用户内 Rank Loss

假设：

直接优化用户内排序比事后第 4/第 5 位重排更接近官方 ACC。

探索：

- `lambda_r`：0.1、0.25、0.5、1.0。
- 是否只在最后 20 个 epoch 打开 rank loss。
- 是否使用 hard pair mining，只强调当前模型排序错误或接近边界的 pair。

成功标准：

- Top-4 ACC 提升。
- 不显著牺牲 DEP。
- 相比边界规则，提升来自整体排序而非单个 subject 的偶然交换。

### Phase 2：跨被试表征学习

#### A4：跨被试 SupCon

假设：

同情绪、不同 subject 的 embedding 应更接近；不同情绪应分离。

正样本：

- 同情绪、不同 subject。
- 优先跨 HC/DEP 的同情绪 pair。

负样本：

- 不同情绪。

探索：

| 参数 | 候选 |
|---|---|
| `lambda_c` | 0、0.05、0.1、0.2 |
| temperature | 0.1、0.15、0.2 |
| batch sampler | balanced by subject、balanced by group、balanced by emotion |

成功标准：

- DEP positive/neutral 可分性提升。
- embedding 的 subject identity 可分性下降但情绪可分性不下降。

#### A5：DMMR-lite 预训练

假设：

跨被试互重建或去噪预训练可减少 subject identity 信息，提高情绪共性表示。

简化设计：

- Masked temporal reconstruction。
- Masked channel reconstruction。
- 同情绪跨被试 representation reconstruction。
- 隐层 mixup，不在原始标签含混的 subject 间乱混。

探索：

- 先仅使用赛事训练集做自监督预训练。
- 再加入 SEED/FACED/MODMA 做无监督 EEG 预训练。
- 微调时只用赛事训练标签。

成功标准：

- 预训练后的 FMENet 比从头训练更稳定。
- 多 seed std 下降。
- DEP 不下降。

### Phase 3：外部数据预训练

#### A6：FACED + SEED 外部情绪预训练

假设：

FACED 的 32 通道、视频诱发、positive/neutral 结构比 SEED 更接近赛题。

标签映射：

- FACED positive：amusement、inspiration、joy、tenderness。
- FACED neutral：neutral。
- FACED negative：不映射成 neutral，可用于对比学习负样本或暂不使用。
- SEED positive/neutral：保留；negative 暂不参与主二分类。

三阶段训练：

1. 无监督 EEG 预训练：FACED + SEED + MODMA + 赛事训练。
2. 外部情绪监督预训练：FACED + SEED positive/neutral。
3. 目标域微调：只用赛事训练集，学习最终分类头和少量 backbone 参数。

跨数据集对齐：

```text
L = L_emotion + lambda_rank L_rank + lambda_con L_contrast + lambda_cov L_CDA
```

搜索：

| 参数 | 候选 |
|---|---|
| `lambda_cov` | 0、0.005、0.01、0.02、0.05 |
| fine-tune lr ratio | backbone=head 的 0.1、0.3、1.0 |
| channel mapping | nearest 30、learned ESM from full channels |

成功标准：

- 目标域微调后提升，而不是只在外部数据上提升。
- 不出现外部数据域特征主导。
- 与无外部预训练版本相比，多 seed mean 提升。

### Phase 4：HC/DEP 共享 + 残差专家

#### A7：用户级疾病门控的共享/群体专家

假设：

疾病状态应作为用户级门控或残差信息，不应直接主导情绪分类。

结构：

```text
FMENet encoder
  -> shared emotion head
  -> HC residual head
  -> DEP residual head
  -> HC/DEP gate head
```

用户级门控：

```text
q_u = mean_i P(DEP | X_{u,i})
s_i = beta * s_shared_i
    + (1 - beta) * ((1 - q_u) * s_HC_i + q_u * s_DEP_i)
```

探索：

| 参数 | 候选 |
|---|---|
| `beta` | 0.5、0.7、0.8 |
| group loss weight | 0、0.05、0.1、0.2 |
| residual head capacity | linear、1-layer MLP |

成功标准：

- DEP ACC 提升或至少不下降。
- HC 不出现大幅下降。
- 用户内同一 subject 使用统一 `q_u`。

### Phase 5：高差异模型组合与 OOF stacking

#### A8：三模型组合

建议最终只保留三类高差异模型：

1. FMENet-DG：raw EEG + EA + ESM/MTC + rank/SupCon/domain。
2. 统计特征模型：DE、PSD、Hjorth、线长、不对称、额叶-后部差异。
3. Riemannian/协方差模型：频带协方差、tangent space、shrinkage LDA/Logistic。

暂时降权或删除：

- 视频刺激原型专家。
- 多层手工功能连接规则。
- 神经动态门控。
- 高度相关的多个深度模型。

OOF stacking：

- 每个基础模型必须生成 subject-wise OOF prediction。
- 二级融合器只使用 OOF 分数训练。
- 每个用户内部先做 rank normalization，再融合。
- 融合权重非负且和为 1。

探索：

| 融合器 | 候选 |
|---|---|
| 简单网格 | step 0.05、0.1 |
| 非负 logistic | L2 正则 |
| 坐标下降 | 在 simplex 上搜索 |

成功标准：

- OOF stacking 提升 mean ACC 或降低 std。
- 不是依靠某个 fold 的偶然高分。
- 最终 public test 只使用全训练集重训模型和由 OOF 确定的固定融合规则。

### Phase 6：可选测试时无监督适配

#### A9：TTA / test-time alignment

前提：

赛题规则允许使用同一个测试用户的 8 个无标签 trial 计算归一化或适配统计量。

可尝试：

- test-time EA。
- subject-level batch norm statistics。
- entropy minimization 不推荐作为第一选择，风险较高。

成功标准：

- 只用训练集模拟 public-like 的 validation subjects 测试 TTA。
- TTA 参数不得用真实测试标签。

## 6. 实验矩阵

| ID | 实验 | 核心问题 | 是否需要外部数据 | 预期优先级 |
|---|---|---|---|---|
| A0 | 当前最终方案 | baseline | 否 | 已完成 |
| A1 | EA | 被试级协方差对齐是否提升 | 否 | 很高 |
| A2 | FMENet | 更强 raw EEG backbone 是否提升 | 否 | 很高 |
| A3 | Rank Loss | 训练目标是否更贴近 Top-4 | 否 | 很高 |
| A4 | SupCon | 跨被试同类表征是否更稳 | 否 | 高 |
| A5 | DMMR-lite | 自监督/互重建是否增强泛化 | 可选 | 高 |
| A6 | FACED/SEED 预训练 | 外部情绪 EEG 是否有效 | 是 | 高 |
| A7 | HC/DEP 残差专家 | 群体差异是否可控利用 | MODMA 可选 | 中高 |
| A8 | OOF stacking | 降方差和稳健融合 | 否 | 很高 |
| A9 | TTA | 测试用户无标签统计是否有用 | 否 | 中 |

## 7. 实验记录要求

每个实验必须记录：

- Git commit 或实验版本号。
- 数据版本和路径。
- subject fold 列表。
- random seed。
- 超参数。
- 每 seed overall / HC / DEP / std。
- 每 subject Top-4 正确数。
- 输出提交文件格式检查。
- 是否使用外部数据。
- 是否使用公开测试无标签统计。

每个实验必须输出：

```text
outputs/<experiment_id>/summary.json
outputs/<experiment_id>/fold_metrics.xlsx
outputs/<experiment_id>/oof_predictions.npz
outputs/<experiment_id>/public_submission.xlsx
outputs/<experiment_id>/experiment_notes.md
```

## 8. 决策规则

### 8.1 单模块保留规则

保留：

- 多 seed mean 提升。
- 至少 3/5 seeds 提升。
- DEP 不下降或下降小于 0.005 且 overall 提升明显。
- 模块复杂度与收益匹配。

不保留：

- 单 seed 提升但 mean 不提升。
- 只提升 HC、明显伤害 DEP。
- 依赖公开测试人工调参。
- 需要大量新规则但不可解释为训练目标改进。

### 8.2 最终提交选择

最终候选不以单个最高 proxy 分数决定，而按以下优先级：

1. mean ACC。
2. seed 稳定性。
3. DEP ACC。
4. OOF stacking 一致性。
5. public test 无标签分布是否异常。
6. 模型复杂度与复现风险。

## 9. 风险与应对

| 风险 | 表现 | 应对 |
|---|---|---|
| 小样本过拟合 | 单 seed 高、mean 不高 | 多 seed + nested CV |
| DEP 样本少 | DEP 大幅波动 | group-balanced sampler、较小残差专家 |
| 外部数据域偏移 | 外部预训练后目标域下降 | 小学习率微调、小权重 CDA、只保留目标域有效版本 |
| 规则过拟合 | 后处理越来越复杂 | 改为 rank loss 和 OOF stacking |
| 测试集不可见 | 无法确认 hidden ACC | 只做稳健 proxy，避免过度声明 |

## 10. 明确不做

第一阶段不做：

- Emoji/FELB 重建。
- 复杂新解释图或解释模块。
- 更多手工第 4/第 5 位规则。
- 直接拼接 SEED/MODMA/FACED 后训练。
- 只做 frozen EEG foundation model + linear probe。

可后期探索但低优先级：

- LaBraM/EEGPT/CBraMod 作为候选 expert。
- EmotionCLIP。
- 大规模测试时自适应。

## 11. 建议里程碑

### M1：验证协议与 baseline 固化

目标：

- 固化 A0 指标。
- 输出可复用评估表。
- 确认所有后续实验都不泄漏 subject。

### M2：EA + Rank Loss 快速验证

目标：

- 在现有 backbone 或轻量 FMENet 上完成 A1/A3。
- 判断是否能稳定超过 0.8333。

### M3：FMENet-DG 主干

目标：

- 完成 ESM + MTC backbone。
- 与 EEGNet-CORAL、SupCon MLP 对比。

### M4：跨被试训练目标

目标：

- 加入 SupCon、DMMR-lite、稳健增强。
- 降低多 seed 方差。

### M5：外部数据预训练

目标：

- 引入 FACED/SEED。
- 验证外部预训练是否在目标域提升。

### M6：最终 OOF stacking 与提交

目标：

- 只保留 FMENet、统计、Riemannian 三类高差异模型。
- 形成最终固定融合规则。
- 生成最终公开测试提交。

## 12. 最终推荐路线

最先尝试的三个改动：

1. 被试级 shrinkage Euclidean Alignment。
2. 用户内 pairwise rank loss。
3. FMENet 风格 ESM + MTC backbone。

第二阶段再做：

1. 跨被试 SupCon。
2. DMMR-lite 自监督/互重建预训练。
3. FACED + SEED 外部情绪预训练。
4. HC/DEP 共享 + 残差专家。
5. FMENet + 统计模型 + Riemannian 模型的 OOF stacking。

最终判断标准不是某一次 public-like proxy 达到更高，而是能否在严格 subject-wise、多 seed、无泄漏的条件下稳定提升。隐藏测试集不可见，因此所有结论都必须写成“本地 proxy 证据支持”，不能写成“已证明隐藏测试集提升”。
