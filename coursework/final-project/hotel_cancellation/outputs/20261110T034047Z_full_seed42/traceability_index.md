# 结果使用与追溯

主 Notebook 已执行并保存输出，代码单元格数 13。原始训练、绘图兼容问题、恢复执行都有日志。恢复仅复用通过哈希与划分核验的产物，不改模型选择规则。

| 展示项 | Excel 位置 | 下游到上游追溯 |
|---|---|---|
| 主森林 F1 | Summary!D10 → Metrics!M9 | Metrics!G9:J9 → Pred_main!D/H → main_holdout_predictions.csv |
| 主森林 ROC-AUC | Summary!E10 → Metrics!P9 | Score_groups 的同概率分组、累计计数和正负配对 → Pred_main |
| 主森林 AP | Summary!F10 → Metrics!Q9 | Score_groups 的 AP_contribution → 原始概率、正负计数 |
| 内外部比较 | Summary!A25:I27 → Metrics!A10:Q11 | reduced_A_holdout_predictions.csv / external_B_predictions.csv |
| 阈值 | Metrics!D9 与 Thresholds | main_oof_predictions.csv 与 main_Forest_threshold_search.csv |
| 95% 区间 | Intervals | Bootstrap → bootstrap_samples.csv → 固定 hold-out 预测 |
| 派生字段 | 源数据工作簿 Bookings_A!T:Z | 原始 A 的 19 列 → data/source_manifest.json 的 SHA-256 |

## 需要保留的限制

- 按原始 17 个预测字段定义的 group 没有跨训练／测试重叠。最终特征会丢弃原始日号，因此仍有 41 条测试记录在投影后的特征上与训练记录一致。这不等于证明它们是同一订单，也不能把原始分组检查写成“所有最终模型向量零重合”。敏感性表记录了这个口径。
- Forest 与 Tree 的配对 F1 差值 95% 区间为 [-0.0293, 0.0301]，跨越零。Forest 按训练侧 CV 选定，但不能据此宣称对 Tree 确定优胜。
- 部分依赖固定其他字段，可能形成与派生字段关系不一致的组合；仅作模型关联描述，不作因果或运营收益解释。
- B 来自接近到店前一天的回顾性记录，不能认证最初预订时点效果；儿童合并和 no-show 标签有语义差异。
- 敏感性和解释在主模型冻结后开展，不用于反向调参。未做 nested CV；搜索 CV 均值有选择偏差。
- 本次落实可行性协议中的模型和验证主链；额外探索性假设检验并未实现，不能把整个 Proposal 的所有可能分析都标为完成。

## 离线核验

在项目目录执行 `/opt/anaconda3/bin/python verify_provenance.py`，检查原始文件、协议、实现和运行产物的哈希。训练实现保留在 source_snapshot/project.py，绘图与重采样索引优化版本在 project_postprocessing_v2.py；manifest 明确区分版本。
