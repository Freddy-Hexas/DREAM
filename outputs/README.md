# 输出目录说明

本目录保留最终报告中使用到的轻量预测、报告和提交结果。这里的 `contest_oof` / `proxy_oof` 来自多种不同 provenance；部分结果在完整 OOF 标签上选择融合参数，最终 0.8333 则是频繁配置重放到完整有标签 proxy 的 descriptive 分数。它们均为 legacy artifact，不会被新的 strict stacker 接受。

- `predictions_*.npz`：各专家分支、功能连接残差、疾病状态感知融合和最终边界重排的轻量预测缓存。
- `final/`：最终采用的第 4/第 5 位边界重排提交文件、预测明细与 summary。
- `reports/`：关键实验阶段的 JSON/XLSX/Markdown 结果记录。
- `strict/<experiment_id>/`：新 leakage-resistant pipeline 的独立实验目录；只有经过 schema 与 manifest 校验的 `strict_oof_predictions.npz` 才属于 strict evidence。

大型 raw trial cache、SEED/MODMA 缓存和大模型中间产物没有纳入本仓库，可由脚本按需重新生成。
