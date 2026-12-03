# 酒店预订取消预测项目重跑可行性方案

制定日期：2026 年 11 月 10 日。适用团队：CISC7204 Class D Team 04。

## 结论与实施边界

项目可以按原 Proposal 重跑。数据集 A 已从原方案指定的 GitHub 来源实际下载，行列数和类别数与 Proposal 一致；三个候选模型适合这一规模的表格数据，核心实验无需 GPU。完整调参的用时需先做计时试验，不能保证在某个固定小时数内完成。

执行分为两个交付阶段：先完成 A 的数据核验、三模型比较及内部验证，取得可以支持汇报的真实结果；再完成原方案中的外部验证、敏感性分析和解释性补充。后者仍属于项目范围，未完成时明确列为 work-in-progress。

本文件是执行方案，不是训练完成报告。目前只完成来源核实和 A 的结构／边界初审，没有训练模型，也没有复现现有 PPT 的性能数字。重跑的目标是重新生成可追溯结果，不以得到 F1=.782、ROC-AUC=.931 或阈值=.48 为验收条件。

数据只采用原 Proposal 已指明的 A、B，不替换成其他酒店数据，不合并 A、B 训练，不用参考 Notebook 的结果代替团队运行结果。软件官方文档只用于方法核对，不增加实验数据来源。

## 一 原方案依据和来源清单

设计依据为原 Proposal 第 3–4 页研究问题与目的、第 4–6 页数据和质量检查、第 7–11 页方法与外部验证、第 11–13 页成功标准及协作安排。页码指 PDF 实际页序，包含封面。

| 对象 | 原 Proposal 指定来源 | 用途与限制 |
|---|---|---|
| 数据集 A | [Kaggle Hotel Reservations](https://www.kaggle.com/datasets/ahsan81/hotel-reservations-classification-dataset) | 主建模数据；不得从 B 推断 A 的地理、币种或字段记录时间 |
| A 的可获取副本 | [Proposal 指定的 GitHub 项目目录](https://github.com/SUKHMAN-SINGH-1612/Data-Science-Projects/tree/main/Hotel%20Reservations%20Cancellation%20Prediction) | 本次已从其中的 `Hotel Reservations.csv` 下载；不混用两个来源的不同版本 |
| 数据集 B | [Kaggle Hotel booking demand](https://www.kaggle.com/datasets/jessemostipak/hotel-booking-demand) | 仅作固定模型的外部验证／迁移压力测试，不训练、不调参 |
| B 的字段与来源说明 | António、de Almeida、Nunes 的 [原文](https://doi.org/10.1016/j.dib.2018.11.126)，及[作者机构保存的全文](https://repositorio.iscte-iul.pt/bitstream/10071/16929/1/Hotelbookingdemanddatasets.pdf) | 这是 Proposal 已引用论文的全文，用于核实字段含义与时间，不是新数据集 |
| 参考 Notebook | 同一 GitHub 目录中的 Hotel Reservations Cancelation Prediction.ipynb | 仅作理解数据的参考；独立实现数据划分和模型，不照搬分数 |

A 的本次冻结副本：`source_checks/Hotel Reservations.csv`，大小 3,240,604 字节。

SHA-256：`d25e1d4680b2b91bcf5fd0a6b690f26c3bdfd52eb4e434e69018cb7bd60f6782`。

B 的来源页面已定位，但本次通过 Kaggle 标准下载接口请求返回 HTTP 404，尚未取得 CSV。因此 B 的真实文件获取是外部验证启动条件，不能把“页面存在”写成“文件已获取”。下一步通过该原始 Kaggle 页登录下载；若依然不可用，记录访问失败，保留 B 阶段为待完成，不擅自采用新镜像。

下载时记录页面地址、实际下载地址、获取时间、版本、文件名、字节数、SHA-256 和许可信息。保留原始文件不覆盖。若团队已有原始 A 文件，应先比较哈希；哈希不同时比较字段、记录和类别数，说明版本差异后再确定使用哪一份。

## 二 已完成的 A 数据初审

检查脚本：`source_checks/check_source_a.py`；主要结果保存在 `source_checks/audit_A.json` 和 `source_checks/audit_A_details.json`。本轮不计算模型性能，也未用这些边界检查调整模型。

| 项目 | 本次实际检查 | 对重跑的影响 |
|---|---:|---|
| 行数／列数 | 36,275／19 | 与 Proposal 一致 |
| 目标类别 | Canceled 11,885；Not_Canceled 24,390 | 正类定义固定为取消=1 |
| 缺失单元格 | 0 | 原始 A 无缺失，不代表日期转换后无缺失 |
| 唯一 Booking_ID | 36,275 | ID 不进入模型 |
| 完整行完全重复 | 0 | ID 唯一使这个检查不能替代特征重复检查 |
| 零房价 | 545 | 保留并标记，进入敏感性分析 |
| 房价最大值 | 540 | 币种未经原始说明核实前，不加 € 符号 |
| 无效到店日期 | 37 | 全部为 2018-02-29；不能直接构造星期，也不能偷偷改成 2 月 28 日 |
| 零晚住宿 | 78 | 需保留并标记；不能自动解释为坏数据并删除 |
| 零总人数 | 0 | 仍保留后续输入校验 |
| 不含 ID 和目标的重复特征组 | 3,160 组 | 用于分组划分，防止同样的预测信息跨训练／测试 |
| 上述重复组包含的全部记录 | 13,568 | 应用于“多少条记录共享预测特征”的描述 |
| 不含 ID 和目标的重复冗余行数 | 10,408 | 与“全部处于重复组的记录数”是不同指标 |
| 相同预测特征但标签不同的组 | 133 组 | 不能按标签拆开这些组，也不能任意改标签 |

原材料的 10,275 可以复现，但它是**去掉 ID、保留目标标签后的重复冗余行数**，不是“不含标签的共享特征记录总数”。目标标签不能用来构建防泄漏 group。新材料应同时写清 group 定义和统计口径，不能继续把 10,275 称为共享预测向量的全部记录。

建议主分析保留这 36,275 行：无效日期仅令派生星期为 Unknown，保留原始年／月记录；零晚数和零价保留并留审计标记。标记默认只用于审计，不自动加入预测特征。另做分别排除 37 条无效日期、78 条零晚记录的敏感性实验；重叠记录按唯一行 ID 计数，不能简单把人数相加。

## 三 先冻结的实验协议

### 1 研究目标与指标

保留原来的三个问题：

- RQ1：哪些预订和客人特征与取消相关，方向与稳定性如何？
- RQ2：这些信息能否在类别不平衡下有效区分取消与不取消？
- RQ3：逻辑回归、决策树和随机森林在预测表现与可解释性上如何取舍？

以订单为分析单位，目标为 Canceled=1、Not_Canceled=0。F1 为主要调参指标，ROC-AUC 为同分时的辅助指标；同时报告 Precision、Recall、Accuracy、PR 指标、Brier 和混淆矩阵。F1≥.60、ROC-AUC≥.80 保留为 Proposal 的质量目标，不能据此重复挑选测试划分直到达标。

PR 指标统一使用 `average_precision_score`，表头写 `Average Precision (AP)`。如果为了与原文相接称作 PR-AUC，应注明使用 AP 定义，不能将它与梯形积分得到的曲线面积混用。两者并不完全相同。[官方说明](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.average_precision_score.html)

### 2 分组和留出集

A 的主实验以所有原始预测字段构建 group，即排除 Booking_ID、booking_status 后剩下的 17 列。先做无学习的格式规范化，如去空格；不先做全数据均值填补、缩放或分位数截断。组 ID 用稳定哈希或持久化的组映射表生成。

推荐用 `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)`，在看任何模型分数前固定第一个切分：约 80% 为 development，约 20% 为 hold-out。组约束优先，实际比例不要求精确 80/20。保存每行归属，报告两边样本数、group 数和正类比例。

Development 内再固定五折 StratifiedGroupKFold，三个模型和 Dummy 使用完全相同的折。检查每折包含两个类别，并断言 development／hold-out 和每折 train／validation 的 group 交集均为空。[官方说明](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.StratifiedGroupKFold.html)

如果无法恢复团队旧代码、旧划分和旧参数，应称为“按原 Proposal 重新实现的实验”，不能称为“精确复现旧结果”。不要为了接近现有 PPT 的 7,089 个测试样本或某一分数更换种子。

### 3 数据探索和预处理

数据来源、schema、ID、重复和日期合法性可先审计；用于决定特征、异常处理或模型的探索，限定在 development。完整数据描述图可以在协议和模型冻结后另行生成，并清楚标注 n，不能再反过来调模型。

- 分类字段 OneHotEncoder，未知类别忽略；到店月份按类别处理，不当成从 1 到 12 的线性数值。
- 逻辑回归数值列标准化；树模型数值列不缩放。
- 所有需要 fit 的填补、缩放、分位数截断放进每个模型的 Pipeline／ColumnTransformer 内；不在全数据或 B 上 fit。
- 初次主模型使用原始价格与 lead_time；按 Proposal 做 1%／99% winsorisation 敏感性版本，分位点只从训练折计算。
- 不使用 SMOTE、神经网络、XGBoost 或额外外部数据；这些不在本轮原方案范围内。

### 4 特征表

主实验保留 Proposal 的预订时长、人数、房型、餐食、渠道、价格、历史行为等信息，明确假设其为预订时可用的输入。增加六个派生字段：

| 字段 | 固定定义 |
|---|---|
| total_nights | no_of_weekend_nights + no_of_week_nights |
| total_guests | no_of_adults + no_of_children |
| price_per_guest | avg_price_per_room / max(total_guests, 1) |
| is_family | no_of_children > 0 |
| arrival_weekday | 由合法年月日计算，37 条非法日期记为 Unknown |
| season | Dec–Feb / Mar–May / Jun–Aug / Sep–Nov；只是月份分组标签，不推断未知地理的气候 |

arrival_month 本来已经存在，只进行类别化，不再算作新增列。完成星期派生后去掉原始 arrival_date（日号）；arrival_year 暂保留，与现有 PPT 的分析相接，并另做去掉年份的稳定性检查。保存实际最终列名，避免“六个衍生特征”与代码不一致。

总人数／成人儿童、总晚数／分晚数有确定性依赖。L2 逻辑回归可以用于预测，但系数不能简单解释成独立变量的无偏影响。解释性补充使用预先定义的去冗余字段集，或明确这种条件解释限制；不把它们的常规 VIF 或未经说明的 Wald 区间当作可靠结论。

### 5 三模型和调参预算

完整阶段沿用 Proposal 的搜索范围：

| 模型 | 固定配置 | 搜索范围与预算 |
|---|---|---|
| Dummy | strategy=most_frequent | 不调参；保存概率输出与类别输出 |
| Logistic regression | L2；balanced；lbfgs；max_iter=2000 | C=.01,.1,1,10；4×5=20 次 CV 拟合 |
| Decision tree | balanced；seed=42 | max_depth=3,5,7,10,None；min_samples_leaf=1,5,10,20；min_samples_split=2,10,20；ccp_alpha=0,.001,.01；180×5=900 次 CV 拟合 |
| Random forest | balanced_subsample；seed=42 | n_estimators=300,500,800；max_depth=10,20,None；min_samples_leaf=1,3,5,10；max_features=sqrt,log2,.5；随机抽 50 个候选×5=250 次 CV 拟合 |

这些次数不含最终 refit、OOF 预测和敏感性实验。RF CV 部分约需生成 75,000–200,000 棵树，不能把它称为一个极轻量任务。

并行只放一层：SearchCV 并行时，RF 内部 n_jobs=1；单次最终 RF fit 可使用有限 CPU 核数。记录耗时和内存峰值，避免两层都 n_jobs=-1 导致资源拥堵。

时间紧时可以先运行无广泛调参的三模型版本；或预先缩小搜索，例如 DT 16 个候选、RF 12 个候选且 300 棵树。它们仅作为 preliminary 版本，须记录与 Proposal 全预算的差异，不能宣称完整搜索已完成。预算必须在查看 hold-out 分数前确定。

### 6 模型选择、阈值和最终评价

先按 development CV F1 选择超参数和候选模型，ROC-AUC 作为同分时的辅助参考，同时披露解释性取舍。不能先看三个模型的测试结果，再依据其测试排名声称自己独立选出了赢家。

固定超参数后，在 development 的五个 group folds 上生成 OOF 概率，在预先固定的候选阈值 .01–.99（间隔 .01）中最大化 F1；并列选更接近 .50 的阈值，再并列取较高者。阈值不预填 .48。OOF 只用于训练侧选择，经过调参的 OOF 最优成绩不能当作无偏泛化分数。

若需要无偏的“整个选择流程 CV mean±SD”，使用外层五折评估、内层调参／阈值选择的 nested CV，作为完整阶段补充；算力不足时保留普通 CV 搜索摘要并注明选择偏差，不伪称 nested CV。

最后在整个 development 上 fit；对 hold-out 生成一次预测概率，统一计算 .50 和 OOF 固定阈值下的所有指标。三个候选模型均可以按预注册协议报告测试表现，但推荐模型已经在 development 阶段选定，不再改阈值或参数。测试概率保存后重复核算指标是同一结果的核查，不等于重新试模型。

置信区间按 Proposal 做 1,000 次 bootstrap，建议以 hold-out 的 group 为重采样单位，避免把重复特征记录当完全独立样本；记录未包含两个类别等无效重采样。固定预测后重算指标即可，不需训练 1,000 个森林。比较模型时使用相同 group 重采样的配对差值区间，不凭两个单独区间是否重叠就宣布显著性。

校准展示 Brier 和 reliability curve；如进一步做校准模型，只能在训练侧拟合并另列实验。没有业务成本数据时，F1 最优阈值仅是统计工作点，不能称为酒店经济收益最优阈值。[阈值选择官方说明](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.TunedThresholdClassifierCV.html)

## 四 数据集 B 外部验证的可行设计

### 时间和语义边界

原论文明确采用相对到店前一天的记录时点，而非保证全部字段在最初预订创建时就固定。这意味着 B 可以支持跨数据集的回顾性迁移测试，但不能直接证明“预订创建瞬间”的真实线上效果。A 同样缺少事件级历史，booking-time 可用性须作为假设披露。

不把“数据表有该字段”直接等同于“预订创建时已知”。主实验增加去除特殊请求、停车和价格的保守特征敏感性检查；即使去除，也不能因此认证其余字段全部有时点证明。

### 九特征的建议冻结版本

现有材料没有给出可以恢复的九字段最终清单。以下是**本次执行建议**，来源均为 Proposal Table 5，但需要在修订记录中明确，不能说它就是旧实验用过的清单：

| A 侧输入 | B 侧映射 |
|---|---|
| lead_time | lead_time |
| no_of_adults | adults |
| no_of_children | children + babies，按 Proposal 原映射；儿童定义仍有差异，需披露 |
| no_of_weekend_nights | stays_in_weekend_nights |
| no_of_week_nights | stays_in_week_nights |
| repeated_guest | is_repeated_guest |
| no_of_previous_cancellations | previous_cancellations |
| no_of_previous_bookings_not_canceled | previous_bookings_not_canceled |
| arrival_month | arrival_date_month，由英文月份映射为 1–12 的类别 |

这九字段 reduced model 不再额外加入衍生列，以免又出现“九特征”实际超过九列。主外部实验排除价格，因为 A 币种／计价方式未证实；排除停车和特殊请求以减少定义与记录时间风险；餐食、房型、渠道继续按 Proposal 排除不强行映射；年份不进入以减少直接的时期编码差异。这些都是选择和限制，需写进方案变更记录。

B 的 is_canceled 按 0/1 使用，检查其是否包括 no-show 并披露它与 A 的标签定义可能不同。不能利用 reservation_status 或 reservation_status_date 构造预测特征；同样不引入 booking_changes、assigned_room_type 等原方案之外或明显较晚的信息。

### 实施顺序

1. 从原 Kaggle 来源取得 B，允许先核查 schema、字段解释和映射；“一次外部评估”指冻结前不看模型在 B 上的性能，不是禁止读取字段名。已有 PPT 已披露 B 成绩，若它们来自真实既有实验，应称为复核／重跑外部验证，不能再把 B 宣称为从未见过的新测试集。
2. reduced model 必须按九字段重新建立不含 y 的 groups，再固定独立的 A development／hold-out 划分；因为全特征不同的记录，在九字段投影后可能变成相同，不能直接假定主实验分组仍防得住重复。
3. 沿用主实验选定的模型家族，在 reduced A development 上调参和选阈值。保存模型与冻结协议，再读取 B 性能。
4. 同一个 reduced 拟合模型、同一预处理、同一阈值分别评估 reduced A hold-out 与 B；不先用整个 A 重训，再把旧的 A hold-out 分数与新模型 B 分数当作同模型比较。
5. 主 A 实验和 reduced 实验的划分可能不同，表格分开；重点比较 reduced A 与 B，不能把不同划分下 full／reduced F1 的差当作纯特征效应。
6. B 缺失按 A 训练侧参数处理，类别映射及排除人数留记录；不使用 B 分布重新 fit 缩放、填补或调阈值。
7. 汇总整体及两家酒店分层指标、n 和阳性比例，讨论分布／语义差异。性能降低如实报告；若需在 B 重新训练或校准，必须另开明确实验，原 B 就不再是该新实验的未见测试集。

B 无法取得时，交付真实内部结果，并把外部验证列为 pending。不得把现有 .687、.525、.476 等数字搬入“新运行结果”。

## 五 运行环境和成本评估

原 Proposal 指定 Python 3.11、pandas、NumPy、scikit-learn、statsmodels、Matplotlib、Seaborn、Plotly。本次核对的工作环境为 Python 3.12.14、arm64；已有 pandas 2.2.3、NumPy 2.3.5，但未安装 scikit-learn、SciPy、statsmodels、Matplotlib、Seaborn、Plotly、joblib，尚不具备直接训练条件。

正式执行优先新建项目独立 Python 3.11 环境，沿用 Proposal 软件栈，解析兼容版本、做导入和小样本冒烟检查后生成版本锁定文件。不要只为省事把现有环境版本硬写成 Proposal 原环境；如改用 3.12，明确记录环境变更。无需购买 GPU 或云服务；8–16 GB 内存可作为起步配置建议，森林并行度和搜索缓存按实际内存调整。

以下是工作量预算，不是已实测运行时间：

| 阶段 | 计划内容 | 初步预算和退出条件 |
|---|---|---|
| P0 来源与协议 | 获取数据、版本哈希、处理规则、列名和分组冻结 | 约 1–2 小时人工；B 下载受访问条件影响 |
| P1 可运行主链 | 环境、数据审计、固定分组、三个默认或小预算模型、基本指标 | 约半个工作日含开发检查；模型耗时先计时 |
| P2 完整内部实验 | 原 Proposal 搜索、OOF 阈值、CI、解释和敏感性 | 额外约 1–2 个工作日人工预算；重搜索可分批续跑 |
| P3 外部与材料 | 获取 B、九字段实验、外部评价、统一报告／PPT／讲稿 | 约半日至一日，前提是 B 与字段映射可用 |

先计时一次代表性 RF（如 300 棵树、一折训练），以及 LR 和 DT 各一折；用“实测单次耗时 × 计划 fit 数”估算串行上限，记录可用并行度后再估算。并行不一定按核数线性加速。用原 50 候选森林预算时，不能在无计时依据下保证今晚必定跑完。

针对 11 月 11 日汇报：优先保证一个已完成、数字真实的 P1；完整 P2／P3 未完成就在 PPT 标 WIP。今晚的提交截止不应被长时间搜索拖住。

## 六 原团队分工下的执行安排

| 成员 | 负责工作 | 复核／交接 |
|---|---|---|
| LIU HAIXIANG | 协议冻结、任务板、版本与截止检查 | 确认每项完成状态有对应文件 |
| GUO YUANQI | 数据审计、重复口径、EDA、指标独立核算 | 复算类别数、混淆矩阵和 F1；检查分组重叠 |
| ZHOU ZIROU | Pipeline、统一划分、三模型、OOF 与外部实验 | 交付模型、参数、预测概率与运行记录 |
| LUO JUNPENG | 原方案与执行差异记录、报告论述 | 把新结果与结论对应，不提前写 RF 必胜 |
| CHAN KA WAI | 决策／运行事件记录、讲稿和答疑 | 更新主讲人口径；对应每个数字的来源 |
| WANG XIAOYANG | EDA／性能／解释图、图表显示检查 | 图不裁切、坐标齐全、分母和样本量可见 |

小规模试跑、完整调参和外部验证应有不同 run_id。所有表图由保存的预测／结果表生成，避免人工把旧分数填回新图。

## 七 最低证据产出和通过标准

建议目录结构如下，全部是计划产出，并非当前已生成：

```text
hotel_cancellation/
  README.md
  protocol.md
  requirements.lock.txt
  data/raw/A.csv, B.csv
  data/source_manifest.json
  src/或 notebooks/          # 独立实现；Notebook可作为团队使用方式
  outputs/<run_id>/
    run_manifest.json         # 版本、命令、时间、随机种子、数据哈希
    audit_A.json
    exclusion_log.csv
    split_membership.csv
    fold_membership.csv
    search_results.csv
    selected_params.json
    oof_predictions.csv
    frozen_thresholds.json
    holdout_predictions.csv
    metrics.csv
    bootstrap_intervals.csv
    feature_importance.csv
    external_mapping.json
    external_predictions.csv
    external_metrics.csv
    figures/
    model.joblib
```

现阶段必须保留原始数据、实际预处理与训练代码、固定划分、最终参数／阈值、预测输出、指标表及运行环境。截图可用于展示，但不能代替数据和预测文件；老师未要求把所有内部证据逐件上传，不必将目录原封不动提交。

内部阶段可交付的判据：

- 来源与哈希清晰，原始样本到分析样本的人数能对上；37 条日期、78 条零晚和 545 条零价有规则和日志。
- 三个模型与 Dummy 使用相同主实验划分；无 group 交叉；所有 fit 操作限定训练侧。
- 能从 holdout_predictions.csv 重算所有展示指标，四格混淆矩阵总数等于测试 n。
- 新阈值由 OOF 决定，不能由测试结果或旧 PPT 决定。
- 不保证达到预设分数；未达标也可作为诚实研究结果，解释限制。
- 图表及口播明确数据范围、模型版本、阈值精度和 n；所有完成状态与证据相符。

完整 Proposal 兑现还需：1,000 次 CI、稳定性、三模型 top-ten 解释、原方案敏感性检查、外部验证、以及逻辑回归 OR 区间等承诺。正则化 LR 的系数区间可用按 development groups bootstrap 并重拟合的近似区间，说明标准化和冗余变量处理；未经方法说明，不能直接贴普通最大似然 Wald 区间。CI 拟合成本单独预算，不把它混同于不需重训的测试指标 bootstrap。

若为节省时间推迟上述项目，应逐项标 pending，而不是把完整清单统一标 MET。相同输入和锁定环境的第二次执行可验证运行可重复性；跨硬件的浮点差异以记录的合理容差处理，不能仅用 seed=42 宣布可复现。

## 八 需同步修订原材料的项目

| 原写法／状态 | 新方案要求 |
|---|---|
| 10,275 shared-vector records | 改成有明确定义的重复组统计；本次主分组涉及 13,568 条记录 |
| 所有日期正常／已派生星期 | 报告 37 条非法日期及 Unknown 规则 |
| Stratified CV／GroupKFold 混用 | 统一写 StratifiedGroupKFold，并披露近似 80/20 |
| 固定七千多测试样本或固定 .48 阈值 | 用新冻结划分和 OOF 实际输出 |
| full RF 与 reduced RF 数字未区分 | 分表列出，标实际列名、split、家族、run_id |
| B 证明 booking-time 跨酒店上线效果 | 改为带时点与语义限制的回顾性迁移测试 |
| 模型只需重新校准就能迁移 | 改为需当地重新验证，可能需重训和校准，尚未验证运营收益 |
| 旧 F1／AUC 和 MET 标签 | 只在能对应旧代码产物时称旧结果；新运行输出替换或标 pending |

执行前不需要重新选择题目或换数据。关键前置条件是：冻结以上处理规则、准备能运行的环境、核对团队是否已有旧实验产物；外部阶段另需取得原来源的 B 文件。以上条件满足后即可开始实际重跑。
