# SpatialTCN 严格验证优化 PRD（V2）

> - 版本：v2.0
> - 日期：2026-07-12
> - 状态：待执行
> - 定位：对 [optimization_prd_zh.md](optimization_prd_zh.md) 的结果驱动补充，不替代原有 V1 路线
> - 相关协议：[strict_experiment_protocol.md](strict_experiment_protocol.md)、[strict_validation_audit.md](strict_validation_audit.md)

## 1. 背景与目标

当前最佳冻结配置为 SpatialTCN、250 Hz、mean pooling、hidden channels 48、2 个完整 dilation cycle、dropout 0.4、EA none。外部预训练使用上海交通大学 BCMI SEED 的 positive/neutral 样本，SEED negative 被排除；下游训练和严格验证使用官方赛事有标签训练集。

当前 Final5 准确率约为 69%，且 screening 中观察到的 Rank 增益没有在 Final5 稳定复现。V2 的目标不是继续扩大同类超参数网格，而是先补齐可比基线和误差诊断，再按风险从低到高验证迁移、采样、长时频谱建模和 DEP 鲁棒性。

本 PRD 不宣称公开测试集或隐藏测试集准确率，也不在本次文档任务中实现算法或启动训练。

本文中的 ACC 除另有说明外，均指本地 strict five-offset mean user-wise Top-4 proxy 指标，不是普通逐片段分类 ACC，也不是官方隐藏测试集 ACC。

## 2. 当前证据

### 2.1 SEED 预训练 Final5

下表来自同一份 `outputs/strict/manifests/final_5seeds.json`：

| 指标 | CE | CE+Rank | 说明 |
|---|---:|---:|---|
| mean Top-4 accuracy | 68.800% | 68.917% | 配对差值 +0.117pp |
| 95% bootstrap CI | — | [-0.717pp, +0.950pp] | 差值 CI 跨 0 |
| DEP accuracy | 60.900% | 61.800% | Rank 相对 CE +0.900pp |
| HC accuracy | 72.750% | 72.475% | Rank 相对 CE -0.275pp |
| pair-order accuracy | 74.200% | 74.479% | 仅小幅改善 |
| 正向 split | — | 3/5 | 2053、2064、2075、2086、2097 中三个为正 |

CE+Rank 相对 CE 的受试者配对结果为 26 人改善、7 人持平、27 人变差。其 +0.117pp 增益远小于不确定区间，不能视为稳定提升。

Rank 模型的 DEP 为 61.8%，HC 为 72.475%，相差 10.675pp。该差距是明确的工程诊断信号，但当前结果不足以单独给出因果或统计显著性结论。

### 2.2 Target-only screening

未使用 SEED 初始化的 mean-250 SpatialTCN screening 结果为：

- CE：69.056%
- CE+Rank：70.389%
- 配对增益：+1.333pp
- 95% bootstrap CI：[+0.111pp, +2.556pp]
- 三个 split 均为正向

这说明 Rank 在 screening 上曾有正向证据，但该结果不能和 SEED Final5 横向拼成迁移结论，因为二者使用的 manifest 不同。

## 3. 证据边界

后续所有结论必须遵守以下边界：

1. screening 的 Rank 增益没有在当前 SEED Final5 中稳定复现。
2. 当前不存在使用同一 Final5 manifest 的 target-only SpatialTCN 对照，因此不能判断 SEED 预训练带来增益还是负迁移。
3. 当前 Final5 已经被观察，只能用于补齐现状归因，不能再作为新方案的独立最终确认集。
4. 新方案在 screening 阶段冻结后，必须使用未观察的 V2 confirmation manifest。
5. 候选模型之间必须共享 split、训练 seed、数据顺序和可共享的随机采样，以降低配对比较噪声。
6. 公开赛事无标签测试集只允许生成提交和无标签诊断，不允许用标签、排名反馈或人工边界反推调参。

## 4. 固定验证协议

### 4.1 开发 screening

- split seeds：`2026, 2031, 2042`
- training seed：`7`
- 外层五折、内层三折，按受试者分组并保持 HC/DEP 分层
- 主要指标：五 offset 平均 user-wise Top-4 accuracy
- 每个消融只改变一个预注册因素
- 所有候选使用 common random numbers

全局冻结基线记为 `V2-B0`：加载当前完整 SEED checkpoint（backbone + classifier），使用 CE+Rank、`lambda_rank=0.25`、`rank_start=epoch1`、`temperature=1.0`，其余配置固定为 SpatialTCN、250 Hz、mean pooling、hidden 48、2 个完整 dilation cycle、dropout 0.4、EA none。P1 开始前，必须先在 screening manifest 上生成该基线 artifact。

每个候选在配置中写入唯一的 `baseline_artifact_id`。首个候选与 `V2-B0` 配对；逐步消融只与已晋级并冻结的直接父候选配对，同时报告相对 `V2-B0` 的累计差值。候选和其直接基线必须共享 manifest、training seed、数据顺序和可共享的随机采样。

screening 晋级需相对其预注册直接基线同时满足：

- 相对预注册直接基线的 paired mean 至少 `+0.005`，即 +0.5pp；
- DEP accuracy 相对直接基线下降不超过 `0.005`，且相对 `V2-B0` 的累计下降也不超过 `0.005`；
- 至少 2/3 split 为正向。

不满足任一条件即停止该方向，不通过扩大同类网格追逐偶然高点。

### 4.2 P0 同 manifest 归因

在现有 `final_5seeds.json` 上补跑 target-only：

- target-only CE；
- target-only CE+Rank；
- 配置、split、training seed 和评估代码与现有 SEED Final5 对齐；
- 与对应 CE 或 CE+Rank artifact 配对时，唯一主要变量是是否加载当前完整 SEED checkpoint（backbone + classifier）。

这组结果只回答“当前 SEED 初始化相对 target-only 是否产生迁移收益”，不得用于选出 V2 冠军，也不得被描述为新的独立确认。

### 4.3 V2 最终确认

新建并冻结 V2 confirmation manifest：

- split seeds：`2108, 2119, 2130, 2141, 2152`
- 冠军模型 training seeds：`7, 17, 29`
- 只运行 screening 阶段已经冻结的冠军与全局冻结基线 `V2-B0`
- 冠军与 `V2-B0` 都运行完整的 5 split × 3 training seeds 交叉积
- 不依据 V2 confirmation 结果修改模型、阈值或数据处理

主 paired mean 对 5 个 split × 3 个 training seed 的 15 个匹配 run delta 等权平均。每个 split 的方向先对该 split 的 3 个 training-seed delta 求平均；“至少 4/5”据此判断。受试者 bootstrap 先把同一受试者在匹配 split、training seed 和 offset 上的 delta 聚合，再以受试者为重采样单位计算 95% CI。

最终确认需同时满足：

- paired mean 至少 `+0.01`，即 +1.0pp；
- 受试者配对 bootstrap 95% CI 下界大于 0；
- 至少 4/5 split 同方向。

DEP、HC 和最差 offset 仍作为必须报告的安全性指标，但不临时增加未量化的确认门槛。若上述三项最终门槛中任一项未达到，结论必须标记为 `inconclusive`，而不是“有效但不显著”。

## 5. 优先级路线

### P0：可比基线与诊断

#### P0.1 补齐 target-only Final5

按 4.2 节完成 CE 和 CE+Rank 对照，输出逐 split 的 paired delta、受试者 bootstrap CI、HC/DEP、offset 和 pair-order 指标。

#### P0.2 错误切片

新增不参与选模的诊断报告：

- 每 subject 的五 offset 准确率、rank-4/rank-5 margin 和 pair-order；
- HC/DEP 分组结果及组间差距；
- 每个视频、canonical video ID 和 source segment 的错误率；
- 每个 offset 的均值、最差值和方差；
- CE 与 Rank 的改善、持平、恶化受试者清单；
- 训练/验证 loss、accuracy、margin 和 gradient norm 学习曲线。

诊断只用于提出下一个预注册假设，不允许在同一完整 OOF 标签上反复筛选并报告最优结果。

#### P0.3 数据与通道质量审计

- 校验 62→30 通道名称、顺序和缺失策略；
- 校验 SEED 200→250 Hz 重采样，以及赛事原始 250 Hz 在候选降采样时的抗混叠流程；
- 比较源域/目标域每通道均值、方差、饱和率、平坦率和异常幅值；
- 检查 10 秒切窗、五 offset、视频 ID 和二分类标签映射；
- 明确 SEED negative 始终不映射为 neutral。

完成 P0 后再决定主要瓶颈是负迁移、训练噪声、长时信息不足还是 DEP 域偏移。

### P1：训练稳定性与迁移消融

按以下顺序逐项筛选，保持网络结构和数据不变：

1. 加载 SEED backbone 后重置二分类 classifier，禁止沿用源域分类头。
2. 使用分层学习率，首个候选固定为 backbone `1e-4`、head `1e-3`。
3. 比较直接全量微调与 freeze 3 epochs 后 gradual unfreeze。
4. 对 backbone 使用 L2-SP，约束其不要无控制地偏离源模型；head 使用普通 weight decay。
5. 单独加入 10% warmup + cosine decay。
6. 在已冻结的 scheduler 配方上单独加入 gradient clipping `1.0`。
7. 在当前父候选上评估 EMA `0.999`。
8. 以与 EMA 相同的父候选单独评估 SWA；EMA 与 SWA 不叠加。

每次只增加一个机制。若 SEED 初始化未优于同 manifest target-only，则迁移正则优先于继续调 Rank。

### P2：offset 与采样优化

当前 batch sampler 每次优化只包含一个 subject 的八个视频，并为每个视频随机选择一个 offset。该设计有利于 subject 内 Rank，但跨 subject 的梯度估计噪声较高，五个 offset 的短期覆盖也不稳定。

按单因素顺序执行：

1. 先把每个 optimization step 改为 4 个 subject、每人 8 个视频，共 32 条样本；保持当前随机 offset 策略。Rank loss 仍在各 subject 内独立计算，再对 subject 求均值。
2. 若多 subject 候选晋级，再单独把 offset 改为确定性的五 epoch 循环，每五个 epoch 完整覆盖一次。
3. CE、Rank 权重及模型结构在上述比较中保持冻结。

若该候选晋级，再依次评估：

1. 同视频不同 offset 的 logit consistency；
2. 同视频跨 offset 的 supervised contrastive loss。

禁止把同一视频的多个 offset 当成独立外层验证样本或在验证阶段求多 offset 融合后冒充单 offset 指标。

### P3：频谱与长时建模

当前 Temporal stem 的 kernel 15、stride 2，加上两轮 `[1,2,4,8]`、kernel 7 的 dilation blocks，使全局池化前单个局部特征的理论感受野约为 375 个原始采样点，即 250 Hz 下约 1.5 秒。mean pooling 虽聚合整个 10 秒窗口，但局部特征对长时依赖的直接建模仍有限。

优先验证两个有明确假设的候选：

#### P3.1 LongRF SpatialTCN

- dilation schedule 扩展为 `[1,2,4,8,16,32,64,128]`；
- hidden channels 固定 48；
- 不同时扩大 dropout、blocks 和 pooling 网格；
- 监控边界 padding 占比和最差 offset。

#### P3.2 raw + filter-bank/DE 双支路

- raw SpatialTCN 支路保持当前配置；
- 第二支路先固定五个频段：1–4、4–8、8–13、13–30、30–45 Hz；
- 使用轻量 filter-bank temporal summary 或 DE 特征编码；
- 在 embedding 层融合，先比较 hidden 48；只有参数量或容量诊断明确时才测试 96；
- 两支路的预处理必须在训练 fold 内拟合。

两类候选分别验证，只有单独晋级后才允许组合。

### P4：DEP 鲁棒性

当前训练集约为 40 名 HC 与 20 名 DEP。首轮固定使用 HC/DEP-balanced sampler：每个 epoch 让 HC 受试者约出现一次、DEP 受试者约出现两次，同时保留 subject 内八视频结构。

执行顺序：

1. balanced subject sampler；
2. GroupDRO，以 HC/DEP 作为训练域并优化最差组风险；
3. 只有前两项有稳定证据后，才评估疾病不变表征；
4. 最后才考虑共享 backbone + HC/DEP residual expert。

公开测试推理不能依赖不可获得的真实 HC/DEP 标签。任何 expert 路由必须使用不需要真实 group 的固定或软路由方案，并单独审计泄漏风险。

### P5：高风险方向

以下方向只在 P0–P4 无法达到目标时进入：

- SEED negative 只用于三分类辅助头或对比学习，不映射为 neutral；
- FACED 或其他公开 EEG 情绪数据用于多域预训练/域适配；
- 针对 Top-4 决策边界的 boundary/listwise loss；
- 仅对低相关且各自严格晋级的模型做 stacking。

降为低优先级：

- 普通 Rank 的大范围 lambda/temperature/start grid；
- 继续盲目扩大 blocks、hidden channels、dropout 和 pooling 网格；
- 同质 SpatialTCN checkpoint stacking；
- 根据公开测试输出手工调整 Top-4 边界。

## 6. 预注册实验矩阵

| ID | 唯一主要变化 | 预注册配对基线 | 阶段 |
|---|---|---|---|
| P0-B0 | 完整 SEED 初始化，相对 target-only CE | target-only CE，同 current Final5 | 归因 |
| P0-B1 | 完整 SEED 初始化，相对 target-only CE+Rank | target-only CE+Rank，同 current Final5 | 归因 |
| V2-B0 | 当前 SEED-CE+Rank recipe | 无；全局参考 | screening 基线 |
| P1-A | 重置 classifier | V2-B0 | screening |
| P1-B | backbone/head 分层 LR | 已晋级 P1-A | screening |
| P1-C | freeze 3 epochs → gradual unfreeze | 已晋级 P1-B | screening |
| P1-D | L2-SP | 当前 P1 冠军 | screening |
| P1-E | 10% warmup + cosine | 当前 P1 冠军 | screening |
| P1-F | gradient clipping 1.0 | 当前 P1 冠军 | screening |
| P1-G | EMA 0.999 | 当前 P1 冠军 | screening |
| P1-H | SWA，作为 EMA 的替代候选 | 与 P1-G 相同的父候选 | screening |
| P2-A | 4 subjects/step | 冻结 P1 冠军 | screening |
| P2-B | 五 epoch offset 循环 | 已晋级 P2-A | screening |
| P2-C | 跨 offset logit consistency | 当前 P2 冠军 | screening |
| P2-D | SupCon，作为 consistency 的后续单独候选 | 当前 P2 冠军 | screening |
| P3-A | LongRF dilation schedule | 冻结 P2 冠军 | screening |
| P3-B | raw + filter-bank/DE 双支路 | 冻结 P2 冠军 | screening |
| P4-A | HC/DEP-balanced sampler | 当前全局冠军 | screening |
| P4-B | GroupDRO | 已晋级 P4-A | screening |
| V2-C | 单一冻结冠军，5 split × 3 training seeds | V2-B0 同 manifest 复跑 | confirmation |

screening 阶段不做全笛卡尔积。表中的“已晋级”是执行依赖：父候选未晋级时，子候选不运行；若需要改走其他已冻结父候选，必须在运行前更新注册表，而不能看完结果后追溯修改。任何组合实验都必须由其各组成项先单独通过晋级门槛。

P0 的迁移收益统一定义为 `SEED 初始化结果 - target-only 结果`，正值表示 SEED 初始化有益。

## 7. 指标与产物要求

每次严格实验至少记录：

- 五 offset mean/min Top-4 accuracy；
- HC/DEP mean/min accuracy；
- pair-order accuracy 与 rank-4/rank-5 margin；
- 每 split、每 training seed、每 subject 和每 offset 指标；
- 相对冻结基线的 paired delta 和受试者 bootstrap 95% CI；
- improved/tied/worsened subjects；
- manifest SHA-256、源码 commit、dirty 状态、完整 recipe 和运行环境；
- 参数量、训练时长、峰值显存与失败原因。

候选间比较必须以同 manifest、同 training seed 和相同行身份为前提。若无法逐行配对，结果只能标记为描述性对照。

## 8. 风险与控制

| 风险 | 控制措施 |
|---|---|
| 重复观察 Final5 导致选择偏差 | current Final5 只做 P0 归因；V2 使用新 seeds |
| 小样本导致随机增益 | common random numbers、配对统计、冠军使用 3 个 training seeds |
| DEP 提升以 HC 退化为代价 | screening 设置 DEP 下限，同时报告两组和最差组 |
| 外部数据产生负迁移 | 同 manifest target-only 对照、重置 head、分层 LR、L2-SP |
| offset 增强造成验证泄漏 | 外层仍按 subject 分组，单 offset 指标保持独立 |
| 频谱支路预处理泄漏 | 所有拟合型变换仅在当前训练 fold 拟合 |
| 过多候选消耗确认集 | 只有一个冻结冠军进入 V2 confirmation |
| 结果难以复现 | clean commit、manifest fingerprint、配置和摘要随代码归档 |

## 9. 非目标

- 不把 SEED negative 映射为 neutral。
- 不使用公开测试标签、排行榜反馈或伪造标签调参。
- 不把 screening 和 Final5 的横向差异当作配对迁移结论。
- 不把当前已观察 Final5 继续当作独立最终确认。
- 不宣称 hidden-test ACC，也不把无标签提交诊断写成准确率。
- 不在本 PRD 阶段实现全部方向或启动大规模训练。
- 不以单次最高值替代预注册门槛和配对统计。

## 10. 推荐执行顺序

1. 完成 P0 target-only Final5 与数据/错误诊断。
2. 根据同 manifest 结果确定迁移是否为主要瓶颈。
3. 依次执行 P1、P2；每项只保留通过门槛的单一配方。
4. 在 P3-A 与 P3-B 中独立筛选长时或频谱改进。
5. 对已晋级配方执行 P4 DEP 鲁棒性消融。
6. 冻结唯一冠军、代码 commit、V2 manifest 和统计方案。
7. 运行 V2 confirmation；达不到全部门槛则标记 `inconclusive`。
8. 仅在上述路线失败后进入 P5。

最终交付不是“更多实验”，而是一条可复现的证据链：同 manifest 基线明确、每次改动可归因、DEP 不被牺牲、未观察 confirmation 能复现至少 +1.0pp 的配对增益。
