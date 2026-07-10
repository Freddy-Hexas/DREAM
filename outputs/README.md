# 输出目录说明

本目录保留最终报告中使用到的轻量预测、报告和提交结果。

- `predictions_*.npz`：各专家分支、功能连接残差、疾病状态感知融合和最终边界重排的轻量预测缓存。
- `final/`：最终采用的第 4/第 5 位边界重排提交文件、预测明细与 summary。
- `reports/`：关键实验阶段的 JSON/XLSX/Markdown 结果记录。

大型 raw trial cache、SEED/MODMA 缓存和大模型中间产物没有纳入本仓库，可由脚本按需重新生成。
