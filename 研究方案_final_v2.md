# CalibNovo：面向 De Novo 多肽测序候选集的模型无关校准重排序与自适应证据融合方法研究方案

## 1. 拟定题目

中文题目：

> 面向 De Novo 多肽测序候选集的模型无关校准重排序与自适应证据融合方法

英文题目：

> CalibNovo: Candidate-set-aware Reranking and Adaptive Evidence Allocation for De Novo Peptide Sequencing

简化标题：

> CalibNovo: Model-agnostic Candidate-set-aware Calibrated Reranking for De Novo Peptide Sequencing

本研究不把重点放在重新训练一个 de novo sequencing 主模型，也不把重点放在单个模型的 phosphopeptide 后处理上，而是研究一个模型无关的 Top-K 候选仲裁框架：

```text
给定任意 de novo 模型输出的 Top-K candidates，
建模候选集合内部的分歧、排序结构和证据缺口，
进行 candidate-set-aware reranking，
再输出 calibrated confidence / q-value，
并判断是否需要调用 RT / MS2 / phosphosite 等昂贵外部证据。
```

一句话目标：

> 把原本藏在 rank 2 / rank 3 / rank K 里的正确候选救回来，并把最终候选置信度校准成可用于 FDR 控制和下游筛选的可靠分数。

Phosphopeptide / phosphosite 不再是唯一主线，而是重点 case study：它最能体现候选分歧、位点歧义和昂贵证据调用的价值。

## 2. 问题定义

现有 de novo peptide sequencing 模型通常会输出一个 top-1 peptide prediction，或输出 beam search / knapsack beam search 下的 Top-K candidates。实际使用时，用户往往只看 top-1 结果及其 raw confidence。

但这遗漏了一个关键信息：

```text
同一张谱图的 Top-K candidates 之间，本身包含丰富的不确定性结构。
```

例如：

```text
rank 1: PEPTIDEK       score = 0.71
rank 2: PEPTLDEK       score = 0.69
rank 3: PEPTIDE        score = 0.66
```

如果 rank 1 和 rank 2 分数非常接近、序列编辑距离很小、质量误差或 fragment evidence 反而支持 rank 2，那么直接相信 raw top-1 并不合理。

本研究解决的问题不是：

```text
这个 top-1 预测能不能信？
```

而是：

```text
同一张谱图的 Top-K 候选中，哪个更可信？
正确答案是否藏在 rank 2 / rank 3？
候选集合内部的分歧是否说明需要调用额外证据？
```

因此，本研究主线是：

```text
Top-K candidate arbitration
    -> candidate-set-aware reranking
    -> calibrated confidence / q-value
    -> adaptive expensive evidence allocation
```

## 3. 与既有工作的边界

本方向必须和 Winnow、Koina / Prosit evidence fusion、SearchNovo、InstaNovo-P、Casanovo、π-PrimeNovo、TSARseqNovo 等工作拉开边界。

| 方向 | 已有工作解决的问题 | CalibNovo 的切入点 |
| --- | --- | --- |
| de novo sequencing model | InstaNovo、Casanovo、PrimeNovo 等直接生成 peptide sequence | 不竞争生成主模型，使用任意模型的 Top-K 输出 |
| confidence calibration / FDR | Winnow 进行 model-agnostic confidence calibration、PEP、q-value、FDR | 不只校准 top-1，而是建模 candidate set 内部结构并做 reranking |
| 多证据重打分 | Koina / Prosit / SearchNovo 等引入 RT、MS2、检索相似性 | 先用 cheap candidate-set features 判断是否值得调用昂贵证据 |
| 推理加速 | π-PrimeNovo、TSARseqNovo 优化 decoder 本身 | 不做更快 decoder，而做 fixed-error 下的 evidence allocation |
| phosphosite localization | InstaNovo-P、DeepFLR 等关注 phosphopeptide / localization | 将 phosphopeptide 作为最能体现候选歧义价值的 case study |

核心区别：

```text
Winnow 更偏 calibrated filtering。
CalibNovo 主线是 calibrated reranking + adaptive evidence allocation。
```

因此，本文不能写成泛泛的 confidence calibration。第一贡献必须是 candidate-set-aware reranking。

## 4. 核心假设

本研究成立的前提是：

```text
Top-K oracle recall 明显高于 raw top-1 recall。
```

也就是说，很多谱图中正确答案已经出现在 Top-K candidates 里，只是原模型的 raw ranking 没有把它排到第一。

如果实验发现：

```text
Top-K oracle recall ≈ raw top-1 recall
```

则 reranking 空间很小，应该停止扩展复杂模型，转向分析 Top-K 覆盖不足或改进 decoder。

因此 Stage 1 的第一个关键实验不是训练 reranker，而是做 Top-K oracle analysis。

## 5. 研究目标

本研究目标分为三个主贡献和一个重点应用场景。

### 5.1 主贡献一：Candidate-set-aware reranking

输入任意 de novo 模型的 Top-K candidates，不只看每个 candidate 自身分数，还利用候选集合内部结构：

```text
top1-top2 margin
top1-topK gap
candidate rank
candidate score relative to top1
Top-K edit distance
candidate consensus score
sequence disagreement entropy
mass error rank
length variance
prefix / suffix agreement
fragment evidence disagreement
```

目标是：

```text
raw top-1  ->  reranked top-1
```

核心指标：

```text
Top-1 peptide accuracy
reranking gain
MRR
NDCG
correct candidate rank improvement
Top-K oracle gap closure
```

### 5.2 主贡献二：Reranking 后的 calibrated confidence / q-value

对 reranked candidate 输出：

```text
P_correct
PEP = 1 - P_correct
q-value
```

这里的目标不是重复 Winnow，而是比较：

```text
raw confidence calibration
pointwise Winnow-style calibration
candidate-set-aware reranker + calibration
```

核心问题：

```text
候选集感知 reranking 是否能提升 calibration 和 fixed-FDR recall？
```

评价指标：

```text
ECE
Brier score
NLL
reliability plot
Recall @ 1% FDR
Recall @ 5% FDR
```

### 5.3 主贡献三：Adaptive evidence allocation

RT prediction、MS2 prediction、site-isomer scoring、neutral loss / ion matching 等证据可能提升重排序效果，但对所有 spectra、所有 candidates 全量调用会带来额外成本。

本研究采用 cheap-first routing：

```text
Easy accept  ->  直接接受 cheap reranker 结果
Easy reject  ->  标记低置信，不调用昂贵证据
Ambiguous    ->  调用 RT / MS2 / site evidence 后 rerank
```

核心指标不只是速度，而是：

```text
evidence call ratio
Recall @ fixed FDR
cost-normalized recall
recall gain per expensive evidence call
average wall-clock time per spectrum
```

### 5.4 重点 case study：Phosphopeptide / phosphosite ambiguity

Phosphopeptide 不再作为全论文唯一主线，而是作为最重要的应用场景之一。

原因是 phosphopeptide 中常见：

```text
backbone 相同但 phosphosite 不同
多个 S/T/Y 候选位点
neutral loss evidence 有价值
site-determining ions 有价值
MS2 predictor / site-isomer scoring 成本较高
```

因此它适合展示 CalibNovo 的两个优势：

```text
candidate-set-aware reranking 能处理 site-isomer 分歧
adaptive routing 能只在位点歧义明显时调用昂贵证据
```

谨慎表达：

```text
site-level confidence
site-level q-value proxy
empirical site localization error
```

在没有严格 target-decoy site-level 设计前，不直接 claim 严格 FLR control。

## 6. 方法框架

整体流程：

```text
Raw MS/MS spectra
      |
      v
Base de novo model inference
  - InstaNovo
  - Casanovo
  - InstaNovo-P
  - other Top-K capable models
      |
      v
Top-K candidate export
  - candidate sequence
  - raw score
  - token score
  - mass error
  - beam rank
      |
      v
Candidate-set feature extraction
  - pointwise candidate features
  - relative rank features
  - set disagreement features
  - consensus features
      |
      v
Cheap candidate-set-aware reranker
      |
      +------------------------------+
      |                              |
      v                              v
Confident spectra               Ambiguous spectra
calibrate directly              call expensive evidence
                                - RT prediction
                                - MS2 prediction
                                - ion matching
                                - site-isomer evidence
                                      |
                                      v
Full evidence reranker
      |
      v
Post-hoc calibration
  - P_correct
  - PEP
  - q-value
      |
      v
Final report
  - reranked peptide
  - calibrated confidence
  - FDR-ready metrics
  - optional phosphosite confidence
  - evidence cost
```

## 7. 输入、输出与标签

### 7.1 输入表

第一版统一成 candidate-level table：

```text
spectrum_id
run_id
project_id
base_model
candidate_rank
candidate_sequence
candidate_score
token_logprob_mean
token_logprob_min
token_logprob_std
precursor_mz
charge
precursor_mass_error_ppm
peptide_length
observed_rt
```

如果模型不能直接导出 token logprob，则先使用可用的 raw score / beam score。模型无关不等于所有模型都提供完全相同字段，而是要求 CalibNovo 能在公共字段上运行，并能利用模型特有字段增强。

### 7.2 标签

基础标签：

```text
y_correct = 1 if candidate peptide matches reference peptide
```

匹配规则需要明确：

```text
I/L 是否合并
修饰是否纳入匹配
允许的质量误差范围
是否使用 database search PSM 作为 reference
```

可扩展标签：

```text
y_backbone
y_modified_peptide
y_phosphosite
```

其中 phosphosite 标签只在 phosphopeptide case study 中使用。

### 7.3 Top-K oracle label

每个 spectrum 需要记录：

```text
has_correct_in_topK
correct_candidate_rank
oracle_topK_success
raw_top1_success
```

这些字段用于回答最关键问题：

```text
是否存在足够多可以被 reranker 救回的样本？
```

## 8. Candidate-set-aware 特征设计

### 8.1 Pointwise candidate features

每个 candidate 自身特征：

| 类别 | 特征 |
| --- | --- |
| 模型分数 | raw score、beam score、score product、rank |
| token 统计 | token logprob mean / min / std、entropy |
| 质量约束 | precursor mass error ppm、residual mass error、mass constraint satisfied |
| 序列属性 | length、charge、modification count、missed mass proxy |
| 谱图质量 | peak count、TIC、noise proxy、explained peak ratio |

### 8.2 Relative rank features

候选相对 top-1 / Top-K 的位置：

```text
score_delta_to_top1
score_ratio_to_top1
rank_percentile
mass_error_rank
length_rank
token_uncertainty_rank
```

这些特征让模型知道一个 candidate 不是孤立存在的，而是在同一 spectrum 的候选集合里被比较。

### 8.3 Candidate-set disagreement features

候选集合整体分歧：

```text
top1_top2_margin
top1_topK_gap
score_entropy
sequence_disagreement_entropy
mean_pairwise_edit_distance
max_pairwise_edit_distance
length_variance
mass_error_variance
```

这些特征用于识别 ambiguous spectra。

### 8.4 Consensus features

候选与 Top-K 共识的接近程度：

```text
candidate_consensus_score
prefix_agreement_with_topK
suffix_agreement_with_topK
aa_position_vote_score
modification_consensus_score
```

直觉是：如果某个 candidate 虽然 raw rank 不是第一，但它更接近 Top-K 共识，同时 mass error 更合理，它可能值得被提升。

### 8.5 Phosphopeptide-specific features

只在 phosphopeptide case study 中启用：

```text
phospho_count
STY_count
possible_phosphosite_count
site_isomer_group_size
site_entropy
site_delta_score
site_determining_ion_coverage
neutral_loss_match_score
phospho_neutral_loss_intensity_ratio
```

这些特征不进入通用框架的必需字段，避免让 CalibNovo 变成只适用于 InstaNovo-P 的专用系统。

## 9. 模型设计

### 9.1 Baseline rerankers

必须先建立简单 baseline：

```text
raw top-1
raw score reranking
mass error reranking
pointwise logistic regression
pointwise LightGBM / XGBoost
```

这些 baseline 用来证明 candidate-set-aware features 的必要性。

### 9.2 Candidate-set-aware reranker

推荐 MVP 路线：

```text
LightGBM LambdaRank / LambdaMART
XGBoost rank:pairwise / rank:ndcg
CatBoost ranking
small MLP with group features
```

训练目标：

```text
同一 spectrum 内，将 y_correct = 1 的 candidate 排在更前。
```

可选损失：

```text
pairwise ranking loss
listwise ranking loss
NDCG-oriented loss
```

第一版不建议直接上复杂深度网络。表格 reranker 更容易解释，也更适合快速做 ablation。

### 9.3 Calibration

Calibration 应该在 reranking 后做。

流程：

```text
candidate-set-aware reranker score
      |
      v
post-hoc calibration
  - Platt scaling
  - isotonic regression
  - temperature scaling
  - calibrated LightGBM probability
      |
      v
P_correct
```

q-value 初版：

```text
PEP_i = 1 - P_correct_i

按 P_correct 从高到低排序：
q_i = min_{j >= i} mean(PEP_1, ..., PEP_j)
```

注意：这个 q-value 依赖 calibration 质量，因此必须报告 ECE、Brier、NLL 和 empirical FDR tracking。

## 10. Adaptive evidence allocation

### 10.1 Cheap-first router

第一版规则：

```text
if P_cheap > tau_accept and margin > m and disagreement < d:
    accept cheap reranker result
elif P_cheap < tau_reject:
    reject / low-confidence
else:
    call expensive evidence
```

候选类别：

| 类别 | 条件 | 操作 |
| --- | --- | --- |
| Easy accept | high confidence、large margin、low disagreement | 直接接受 |
| Easy reject | low confidence、poor spectrum quality | 不调用昂贵证据 |
| Ambiguous | small margin、high disagreement、high oracle uncertainty | 调用 RT / MS2 evidence |
| Site ambiguous | phosphosite isomer conflict、multi-STY | 调用 site-specific evidence |

### 10.2 Expensive evidence

通用证据：

```text
RT prediction error
MS2 spectral similarity
fragment ion matching
explained intensity
```

phosphopeptide 扩展证据：

```text
neutral loss evidence
site-determining ions
site-isomer MS2 similarity delta
```

IM / CCS 只作为 optional module，因为并非所有数据集都有 ion mobility 信息。

### 10.3 Router 评价

不要只报告 runtime。

必须报告：

```text
evidence call ratio
Recall @ 1% FDR
Recall @ 5% FDR
cost-normalized recall
recall gain per expensive call
average wall-clock time per spectrum
```

对照：

```text
cheap only
always-all-evidence
adaptive routing
```

## 11. 数据与模型

### 11.1 第一阶段数据

优先用 InstaNovo 现有可跑通数据做主实验：

```text
ProteomeTools / public benchmark
InstaNovo validation subsets
modified peptide subset
phosphopeptide subset if available
```

第一阶段目标不是覆盖所有数据，而是尽快得到：

```text
raw top-1 vs Top-K oracle gap
cheap reranker gain
calibration gain
```

### 11.2 第二个模型

如果论文要 claim model-agnostic，至少需要第二个 de novo 模型验证。

候选：

```text
Casanovo
π-PrimeNovo
InstaNovo-P
```

最低要求：

```text
同一套 CalibNovo pipeline 可以处理两个不同模型的 Top-K 输出。
在第二个模型上仍有 reranking / calibration gain。
```

如果第二个模型导出字段不足，可以先用公共字段：

```text
rank
score
sequence
mass error
charge
length
```

### 11.3 Phosphopeptide case study

数据：

```text
InstaNovo-P dataset
InstaNovo v1.1 phospho predictions
high-confidence phosphoproteomics PSMs
FGFR2 / 21PTM / Astral validation sets if accessible
```

子集：

```text
phosphopeptide subset
multi-STY subset
site-isomer ambiguous subset
multi-phosphorylated subset
```

## 12. 数据切分

不能只做 random split。

推荐：

| Split | 用途 |
| --- | --- |
| random split | 快速调试 |
| peptide-disjoint split | 防止同一 peptide 泄漏 |
| modified-peptide-disjoint split | 防止同一 modified peptide 泄漏 |
| project-disjoint split | 验证跨项目泛化 |
| model-transfer split | 在一个模型上训练，在另一个模型上测试或微调 |
| optional site-disjoint split | phosphopeptide case study 中验证新 site 泛化 |

主结果至少包含：

```text
peptide-disjoint
project-disjoint
```

否则结果容易被认为是记住 peptide 或项目特征。

## 13. 实验设计

### 13.1 Stage 0：Top-K export

目标：

```text
跑通一个模型的 Top-K 输出
统一 candidate table
保留 raw score、rank、mass error、token score
```

交付物：

```text
predictions_topk.parquet
candidate_table.parquet
data_manifest.csv
```

### 13.2 Stage 1：Top-K oracle analysis

必须先回答：

```text
Top-K 中是否经常存在正确答案？
raw top-1 和 Top-K oracle 的 gap 有多大？
正确候选常落在 rank 几？
哪些谱图类别最容易出现 rank>1 的正确答案？
```

指标：

```text
raw top-1 accuracy
Top-3 oracle recall
Top-5 oracle recall
Top-10 oracle recall
oracle gap
correct candidate rank distribution
```

Go / no-go：

```text
如果 Top-K oracle gap 很小，停止扩展 reranker。
如果 gap 明显，进入 candidate-set-aware reranking。
```

### 13.3 Stage 2：Cheap candidate-set reranker

目标：

```text
构建 pointwise + setwise features
训练 ranking model
比较 raw ranking / pointwise calibrator / candidate-set-aware reranker
```

核心结果：

```text
reranked top-1 accuracy
MRR
NDCG
oracle gap closure
rank improvement
```

### 13.4 Stage 3：Calibration / q-value

目标：

```text
对 reranked candidate 输出 calibrated P_correct
计算 PEP / q-value
比较 raw confidence、Winnow-style pointwise calibrator、CalibNovo
```

指标：

```text
ECE
Brier score
NLL
Recall @ 1% FDR
Recall @ 5% FDR
empirical FDR tracking
```

### 13.5 Stage 4：第二模型泛化验证

目标：

```text
接入第二个 de novo 模型
复用同一套 candidate table schema
验证 reranking / calibration 是否仍有效
```

这是支撑 model-agnostic claim 的关键阶段。

### 13.6 Stage 5：Expensive evidence fusion

目标：

```text
加入 RT / MS2 evidence
比较 cheap only vs full evidence
证明外部证据能提升 ambiguous spectra
```

注意：先做 always-all-evidence，确认 expensive evidence 有用，再做 adaptive routing。

### 13.7 Stage 6：Adaptive routing

目标：

```text
只对 ambiguous spectra 调用 expensive evidence
比较 always-all-evidence 和 adaptive routing
```

主结果：

```text
在接近 full-evidence fixed-FDR recall 的情况下，减少 evidence call ratio。
```

### 13.8 Stage 7：Phosphopeptide case study

目标：

```text
在 phosphopeptide / multi-STY / site-isomer subset 上验证 CalibNovo 的优势
```

报告：

```text
modified peptide accuracy
site-isomer reranking gain
site-level confidence calibration
site-level q-value proxy
empirical site localization error
```

## 14. Baselines

最低 baseline：

```text
Raw top-1
Raw score reranking
Mass error reranking
Pointwise logistic regression
Pointwise LightGBM / XGBoost
Winnow / Winnow-style calibrator
Candidate-set-aware reranker
Candidate-set-aware reranker + calibration
```

证据调用 baseline：

```text
cheap only
full evidence fusion
always-all-evidence
adaptive routing
```

模型 baseline：

```text
InstaNovo
Casanovo or π-PrimeNovo
InstaNovo-P for phosphopeptide case study
```

如果资源不足，第一版可先做：

```text
InstaNovo main experiment
second model small-scale validation
phosphopeptide subset case study
```

## 15. 指标

### 15.1 Reranking metrics

```text
Top-1 peptide accuracy
Top-K oracle recall
MRR
NDCG
correct candidate rank improvement
oracle gap closure
reranking gain over raw top-1
```

### 15.2 Calibration metrics

```text
ECE
Brier score
NLL
reliability plot
calibration slope / intercept
```

### 15.3 FDR metrics

```text
Recall @ 1% FDR
Recall @ 5% FDR
empirical FDR at reported q-value threshold
PEP distribution
```

### 15.4 Cost metrics

```text
average wall-clock time per spectrum
spectra/sec
evidence call ratio
GPU memory
cost-normalized recall
recall gain per expensive evidence call
```

### 15.5 Phosphopeptide metrics

```text
modified-peptide accuracy
phosphopeptide recall
site-isomer reranking gain
site-level confidence ECE
site-level q-value proxy
empirical site localization error
```

## 16. 六个月计划

| 时间 | 目标 | 交付物 |
| --- | --- | --- |
| 第 1 个月 | 跑通 Top-K export，建立 candidate table 和标签 | `candidate_table.parquet`、Top-K oracle report |
| 第 2 个月 | 完成 cheap candidate-set reranker | reranking metrics、oracle gap closure、feature ablation |
| 第 3 个月 | 完成 calibration / q-value，对比 Winnow-style baseline | calibration report、fixed-FDR recall |
| 第 4 个月 | 接入第二个 de novo 模型，验证 model-agnostic | cross-model validation report |
| 第 5 个月 | 接入 RT / MS2 evidence，完成 expensive evidence ablation | evidence feature table、full evidence results |
| 第 6 个月 | 完成 adaptive routing 和 phosphopeptide case study | cost-recall curve、phosphosite case study、paper outline |

## 17. Go / No-go 标准

### 17.1 Stage 1 Go / No-go

继续条件：

```text
Top-K oracle recall 明显高于 raw top-1。
正确候选有足够比例落在 rank 2 / rank 3 / rank K。
```

停止或转向条件：

```text
Top-K oracle gap 很小。
错误主要来自 correct candidate 不在 Top-K。
```

### 17.2 Reranker Go / No-go

继续条件：

```text
candidate-set-aware reranker 明显优于 raw score reranking 和 pointwise classifier。
```

停止或简化条件：

```text
setwise features 没有贡献。
ranking loss 不如简单 pointwise model。
```

### 17.3 Calibration Go / No-go

继续条件：

```text
CalibNovo 在 ECE / Brier / fixed-FDR recall 上优于 raw confidence 和 pointwise calibration。
```

需要回查条件：

```text
accuracy 提升但 calibration 变差。
q-value 与 empirical FDR 偏离明显。
```

### 17.4 Adaptive routing Go / No-go

继续条件：

```text
adaptive routing 接近 always-all-evidence 的 recall，但显著降低 evidence call ratio。
```

停止条件：

```text
昂贵证据本身对 full evidence reranking 无明显贡献。
```

## 18. 风险与规避

| 风险 | 原因 | 规避策略 |
| --- | --- | --- |
| 被认为只是 Winnow 变体 | 如果只做 pointwise calibration，会和 Winnow 重叠 | 第一贡献必须是 candidate-set-aware reranking，并使用 pairwise / listwise 对照 |
| model-agnostic 证据不足 | 只在 InstaNovo 上验证 | 至少加入第二个模型的小规模验证 |
| Top-K oracle gap 不足 | 正确答案不在 Top-K 中 | 先做 oracle analysis；若 gap 小，转向扩大 beam / decoder 改进 |
| 标签噪声 | database search reference 或 phosphosite label 不可靠 | 使用 high-confidence subset，并报告 label source / confidence |
| 外部证据增加成本但收益小 | RT / MS2 predictor 对目标数据不稳 | 先做 always-all-evidence ablation，确认有收益再做 routing |
| phosphosite 结果过度 claim | 没有严格 target-decoy FLR 设计 | 使用 site-level q-value proxy / empirical error，不 claim strict FLR control |
| 方案过大 | reranking、calibration、routing、phosphosite 同时做 | 论文主线只放 reranking + calibration；routing 和 phosphosite 作为增强与 case study |

## 19. 推荐代码结构

```text
calibnovo/
  configs/
    instanovo_topk.yaml
    casanovo_topk.yaml
    reranker_lightgbm.yaml
    calibration.yaml
    router.yaml

  data/
    build_candidate_table.py
    build_labels.py
    build_splits.py
    normalize_model_outputs.py

  features/
    pointwise_features.py
    setwise_features.py
    consensus_features.py
    rt_features.py
    ms2_features.py
    phosphosite_features.py

  models/
    pointwise_baselines.py
    listwise_reranker.py
    calibrator.py
    router.py

  eval/
    oracle_gap.py
    reranking_metrics.py
    calibration_metrics.py
    fdr.py
    cost_metrics.py
    phosphosite_metrics.py

  scripts/
    stage0_export_topk.sh
    stage1_oracle_gap.sh
    stage2_train_reranker.sh
    stage3_calibrate.sh
    stage4_second_model.sh
    stage5_evidence_fusion.sh
    stage6_adaptive_routing.sh

  notebooks/
    01_oracle_gap.ipynb
    02_reranking_gain.ipynb
    03_calibration_fdr.ipynb
    04_model_transfer.ipynb
    05_cost_recall.ipynb
    06_phosphopeptide_case_study.ipynb
```

## 20. 最小可行版本

最小版本不要一开始做 phosphosite 和 adaptive routing。

推荐顺序：

```text
Stage 1: 跑通一个模型的 Top-K 输出
Stage 2: 构建候选标签 y_correct
Stage 3: 做 Top-K oracle recall
Stage 4: 训练 cheap candidate-set reranker
Stage 5: 做 calibration 和 q-value
Stage 6: 加 Winnow / raw confidence 对照
Stage 7: 加第二个 de novo 模型，证明 model-agnostic
Stage 8: 加 RT / MS2 evidence
Stage 9: 做 phosphopeptide case study
Stage 10: 做 adaptive routing
```

第一篇论文最低可发表故事：

```text
Top-K 中有大量可救回正确候选
candidate-set-aware reranker 能提升 top-1 accuracy / MRR / NDCG
reranked confidence 能更好支持 fixed-FDR recall
同一方法能迁移到至少两个 de novo 模型
phosphopeptide ambiguous subset 上收益更明显
```

## 21. 最终定位

CalibNovo 的最终定位不是：

```text
又一个 phosphosite 后处理工具
又一个 confidence calibration 工具
又一个更快的 de novo decoder
```

而是：

```text
模型无关的 de novo Top-K 候选仲裁器。
```

它的核心价值是：

```text
利用 Top-K candidate set 中已经存在的结构信息，
把 raw ranking 没排好的正确候选救回来，
再把 reranked 结果校准成可用于 FDR 控制的可信分数；
对真正困难的谱图，才调用额外 RT / MS2 / phosphosite 证据。
```

一句话版本：

> 做一个模型无关的 de novo Top-K 候选仲裁器，把原本 rank 2 / rank 3 的正确答案救回来，并把候选置信度校准成可用于 FDR 控制的分数；对于困难谱图，再自适应调用 RT / MS2 / 位点证据。
