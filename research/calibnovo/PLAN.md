# CalibNovo Execution Plan

## 执行前必须阅读

开始任何实现或实验前，必须先读：

- `研究方案_final_v2.md`
- `research/calibnovo/AGENTS.md`
- `research/calibnovo/README.md`
- `research/calibnovo/docs/experiment_plan.md`

进入对应实验阶段后，还必须检查并维护：

- 问题记录：`research/calibnovo/artifacts/**/issues.md`
- 实验日志：`research/calibnovo/artifacts/**/run.log`
- 阶段报告：`research/calibnovo/artifacts/**/report.md`

如果上述问题记录、日志或报告还不存在，不视为失败；但一旦进入对应阶段，就必须补齐。任何被跳过的实验、失败命令、异常数据、未满足指标都必须写入对应阶段的 `issues.md` 或 `report.md`，不能只在聊天记录里说明。

## 目标

总目标：验证 CalibNovo 是否能作为模型无关的 Top-K candidate-set reranking + calibration 层成立。

第一目标不是训练 reranker，而是验证：

```text
Top-K oracle recall 是否显著高于 raw top-1
```

只有当正确答案经常已经出现在 Top-K candidates 中，candidate-set-aware reranking 才有研究价值。

MVP 目标限定为：

1. 建立统一的 candidate-level table。
2. 构建 `y_correct` 标签。
3. 完成 Top-K oracle gap 分析。
4. 训练 cheap candidate-set reranker。
5. 完成 reranked score 的 calibration / q-value。

MVP 不包含：

- phosphopeptide case study
- adaptive routing
- full RT / MS2 evidence fusion
- 修改 `instanovo/` 主包逻辑

这些内容只有在 MVP 阶段证明主线成立后再推进。

MVP 只回答 InstaNovo 上的主线可行性。任何论文、汇报或 README 中的 `model-agnostic` claim，必须等 Stage 4 至少完成一个第二 de novo 模型的小规模验证后再写成结论；在此之前只能写作 `InstaNovo-based exploratory validation`。

阶段顺序按完整方法验证组织：先确认 cheap reranker 与 calibration，再做第二模型、expensive evidence、adaptive routing，最后整理 phosphopeptide case study。论文 MVP 写作时可以先呈现 phosphopeptide ambiguous subset 的结果，再把完整 adaptive routing 作为增强实验；但实验记录中必须保留真实执行顺序和依赖关系。

## 当前状态（2026-05-16）

- 已确认并下载官方 `InstaDeepAI/ms_proteometools` 数据集，本地 full parquet snapshot 已校验 split 行数。
- 已用 `instanovo-v1.1.0` 在 `ms_proteometools` validation 1000-row 子集上完成 Top-5 推理，生成 1000 spectra / 5000 candidates。
- Stage 0 已生成真实 candidate table；`candidate_rank` 无重复；`reference_sequence` 和 `candidate_sequence` 无 null。
- Stage 0 已补齐 `project_id` 字段；当前数据源没有真实 project metadata，`project_id` fallback 到 `experiment_name` / `run_id`，已记录在 `data_manifest.csv`、`report.md` 和 `issues.md`。因此当前不能做真实 `project-disjoint` evaluation。
- Stage 1 已扩大到 1000-spectrum Top-5 run：`raw_top1_accuracy=0.515`，`top5_oracle_recall=0.595`，`oracle_gap=0.080`，判断为 `go`。
- Stage 2 已改为 train/calibration/test 三段拆分（600/200/200 spectra），并新增 calibration split 上调阈值的 selective candidate-set reranking。
- Stage 2 held-out test 结果：`raw_top1=0.535`，`raw_score=0.530`，`pointwise_logistic=0.535`，`candidate_set_logistic=0.535`，`selective_candidate_set=0.535`。
- Stage 2 label-policy audit 显示 test split 仍有 reranking headroom：strict-label recoverable non-top1 为 16，I/L-merged labeling 后 recoverable non-top1 为 10。
- Stage 2 error audit 已生成到 `research/calibnovo/artifacts/stage2_reranker/error_audit.*`；audit 显示 recoverable non-top1 candidates 存在，但多数 cheap reranker 仍排不到 rank 1。
- Stage 2 stronger cheap baseline 已补：shallow sklearn histogram-gradient boosting reranker 使用 I/L-merged labels 训练，在 held-out strict test 上达到 `top1_accuracy=0.540`、`MRR=0.568500`，超过 raw top-1 / pointwise baseline；`stage3_gate.ready_for_stage3_calibration=true`。
- 该 Stage 2 增益很小（top-1 只多 1/200 spectrum，MRR gain 约 0.000417），只能视为 ambiguity-aware exploratory signal；下一步不直接进入 Stage 3，而是继续扩大数据和补稳定 split 来验证 Stage 2 是否真正成立。
- 已扩到 `5000 spectra / 25000 candidates`：Stage 1 仍为 `go`，`raw_top1_accuracy=0.463600`，`top5_oracle_recall=0.584400`，`oracle_gap=0.120800`。
- 5000-spectrum Stage 2 顺序 split 结果仍作为诊断：strict-label tuned HGB 未超过 raw top-1，说明 row-order split 存在分布不稳，不作为主结论。
- 5000-spectrum Stage 2 row-order `peptide-disjoint split` 也为 no-go：strict-label tuned HGB `top1_gain=-0.001736`，`mrr_gain=-0.000969`，说明按 peptide 出现顺序切分不稳定。
- 已补 `peptide_hash_disjoint` 主验证：strict-label HGB 在 calibration split 选择超参，在 held-out test 上 `raw_top1=0.466552`，`candidate_set_hgb_tuned_strict=0.476844`，`top1_gain=0.010292`，`MRR` 从 `0.509463` 升至 `0.516295`，`oracle_gap_closure=0.096774`。
- Stage 2 hash split error audit 显示 tuned strict HGB 改变 247 个 top1，救回 33 个、伤害 21 个，净增 12 个 top1，不是偶然救回 1 个样本。
- 已做额外 5 个 peptide-disjoint hash salt 稳定性审计，所有 split 均为 held-out top-1 和 MRR 正增益；结果记录在 `research/calibnovo/artifacts/stage2_reranker_peptide_hash_5000/stability_audit.md`。
- 结论：Top-K oracle headroom 稳定存在；当前 Stage 2 在 5000-spectrum peptide-hash-disjoint 主验证上达到 passed，但增益仍然 modest，只能写成 exploratory Stage 2 pass。
- MPS 可用，但 PyTorch MPS 缺 `aten::_nested_tensor_from_mask_left_aligned`，当前真实推理需要 `PYTORCH_ENABLE_MPS_FALLBACK=1`。
- Raw dataset、prediction CSV、parquet candidate artifacts 属于本地实验产物，不进入 git commit；代码、配置、报告、manifest 可提交。

## 下一步成功标准

继续执行时按以下顺序推进，不跨阶段掩盖失败：

1. 1000 spectra 级别验证已完成，strict 与 I/L-merged label policy 必须继续随 Stage 2 报告保留。
2. 当前 `+0.005` top-1 不能作为 Stage 2 passed；下一步必须扩到 5000 / 10000 spectra，并固定当前 HGB I/L-merged 配置，不再用 test split 调参。
3. Stage 2 真正通过标准是：held-out top-1 稳定超过 raw top-1，MRR 不下降，超过 pointwise baseline，oracle gap closure 为正，error audit 证明不是偶然救回 1 个样本，且 I/L-merged 后仍有 recoverable non-top1 空间。
4. 主结果至少需要 `peptide-disjoint split`；当前 `project_id` 只是 fallback，不能做真实 `project-disjoint split`。只有拿到真实 project metadata 后再补 project-disjoint。
5. 如果扩数据后仍有稳定增益，Stage 2 才写成 passed，并进入 Stage 3 calibration。
6. 如果扩数据后增益消失，Stage 2 写成 no-go，结论降级为 cheap candidate-set features 不足，需要转向 RT/MS2 evidence。
7. 如果只有 I/L-merged 有增益，必须写成 ambiguity-aware exploratory result，不能写成强 reranking claim。
8. Stage 4 阻塞 `model-agnostic` claim：第二模型未验证前，不能把 CalibNovo 写成已被证明的模型无关方法。

## 下一步行动

当前优先级可以进入 Stage 3 calibration，但结论边界必须保守。

1. 不把 I/L-merged HGB 写成主结果；Stage 2 主结果是 calibration-selected strict-label HGB on peptide-hash-disjoint split。
2. Stage 3 只校准 `candidate_set_hgb_tuned_strict_score`，并保留 raw / pointwise / candidate-set logistic 对照。
3. 报告中必须同时保留 row-order split 的 no-go 结果，说明 deterministic order split 不稳定，主结论来自 peptide-hash-disjoint split 和多 salt 稳定性审计。
4. `project-disjoint split` 仍阻塞于真实 project metadata；当前 `project_id` fallback 不能支持该结论。

## 实施阶段

### Stage 0: 统一 candidate table

目标：

- 将一个 base de novo model 的 Top-K 输出统一成 candidate-level table。
- 第一版优先使用 InstaNovo 可跑通输出。

输入：

- InstaNovo Top-K prediction output
- reference peptide / PSM annotation
- spectrum metadata

输出：

- `research/calibnovo/artifacts/stage0_candidate_table/candidate_table.parquet`
- `research/calibnovo/artifacts/stage0_candidate_table/data_manifest.csv`
- `research/calibnovo/artifacts/stage0_candidate_table/report.md`
- `research/calibnovo/artifacts/stage0_candidate_table/issues.md`
- `research/calibnovo/artifacts/stage0_candidate_table/run.log`

关键文件：

- `research/calibnovo/data/normalize_model_outputs.py`
- `research/calibnovo/data/build_candidate_table.py`
- `research/calibnovo/data/build_labels.py`
- `research/calibnovo/data/build_splits.py`
- `research/calibnovo/configs/instanovo_topk.yaml`

最低字段：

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
reference_sequence
y_correct
```

成功标准：

- 每个 `spectrum_id` 可以对应多个 candidate。
- `candidate_rank` 在同一 `spectrum_id` 内唯一。
- `y_correct` 可追溯到明确的 reference source。
- `project_id` 优先来自原始数据集或 PSM metadata；如果当前数据源无法提供，必须在 `data_manifest.csv` 和 `report.md` 中记录 fallback，不能伪造项目字段。
- 缺失字段必须显式记录，不能静默填充成看似真实的值。

### Stage 1: Top-K oracle gap

目标：

- 回答 Top-K 中是否经常存在正确答案。
- 比较 `raw top-1` 和 `Top-K oracle recall`。

输入：

- Stage 0 的 `candidate_table.parquet`

输出：

- `research/calibnovo/artifacts/stage1_oracle_gap/oracle_metrics.json`
- `research/calibnovo/artifacts/stage1_oracle_gap/correct_rank_distribution.csv`
- `research/calibnovo/artifacts/stage1_oracle_gap/report.md`
- `research/calibnovo/artifacts/stage1_oracle_gap/issues.md`
- `research/calibnovo/artifacts/stage1_oracle_gap/run.log`

关键文件：

- `research/calibnovo/eval/oracle_gap.py`
- `research/calibnovo/scripts/stage1_oracle_gap.py`

核心指标：

```text
raw top-1 accuracy
Top-3 oracle recall
Top-5 oracle recall
Top-10 oracle recall
oracle gap
correct candidate rank distribution
```

成功标准：

- `Top-K oracle recall` 明显高于 `raw top-1`。
- 有足够比例的正确候选落在 rank > 1。
- `report.md` 明确写出 go / no-go 判断。

### Stage 2: cheap candidate-set reranker

目标：

- 构建 pointwise + setwise + consensus features。
- 比较 raw ranking、pointwise baseline 和 candidate-set-aware reranker。

输入：

- Stage 0 的 `candidate_table.parquet`
- Stage 1 的 oracle gap report

输出：

- `research/calibnovo/artifacts/stage2_reranker/features.parquet`
- `research/calibnovo/artifacts/stage2_reranker/reranked_candidates.parquet`
- `research/calibnovo/artifacts/stage2_reranker/reranking_metrics.json`
- `research/calibnovo/artifacts/stage2_reranker/report.md`
- `research/calibnovo/artifacts/stage2_reranker/issues.md`
- `research/calibnovo/artifacts/stage2_reranker/run.log`

关键文件：

- `research/calibnovo/features/pointwise_features.py`
- `research/calibnovo/features/setwise_features.py`
- `research/calibnovo/features/consensus_features.py`
- `research/calibnovo/models/pointwise_baselines.py`
- `research/calibnovo/models/listwise_reranker.py`
- `research/calibnovo/eval/reranking_metrics.py`
- `research/calibnovo/scripts/stage2_train_reranker.py`

最低 baseline：

```text
raw top-1
raw score reranking
mass error reranking
pointwise logistic regression
pointwise LightGBM / XGBoost
candidate-set-aware reranker
```

核心指标：

```text
reranked top-1 accuracy
MRR
NDCG
correct candidate rank improvement
oracle gap closure
reranking gain over raw top-1
```

成功标准：

- candidate-set-aware reranker 优于 raw score reranking。
- candidate-set-aware reranker 优于 pointwise baseline。
- feature ablation 能说明 setwise / consensus features 是否有贡献。

### Stage 3: calibration / q-value

目标：

- 将 reranker score 转换为 calibrated `P_correct`。
- 计算 `PEP` 和 q-value。
- 验证 calibration 是否支持 fixed-FDR recall。

输入：

- Stage 2 的 `reranked_candidates.parquet`

输出：

- `research/calibnovo/artifacts/stage3_calibration/calibrated_candidates.parquet`
- `research/calibnovo/artifacts/stage3_calibration/calibration_metrics.json`
- `research/calibnovo/artifacts/stage3_calibration/fdr_metrics.json`
- `research/calibnovo/artifacts/stage3_calibration/report.md`
- `research/calibnovo/artifacts/stage3_calibration/issues.md`
- `research/calibnovo/artifacts/stage3_calibration/run.log`

关键文件：

- `research/calibnovo/models/calibrator.py`
- `research/calibnovo/eval/calibration_metrics.py`
- `research/calibnovo/eval/fdr.py`
- `research/calibnovo/scripts/stage3_calibrate.py`

核心指标：

```text
ECE
Brier score
NLL
reliability plot
calibration slope / intercept
Recall @ 1% FDR
Recall @ 5% FDR
empirical FDR at reported q-value threshold
PEP distribution
```

最低 baseline：

```text
raw confidence calibration
pointwise logistic calibration
pointwise LightGBM / XGBoost calibration
candidate-set-aware reranker + calibration
```

成功标准：

- CalibNovo 在 ECE / Brier / fixed-FDR recall 上优于 raw confidence 和 pointwise calibration baseline。
- q-value 与 empirical FDR 不出现明显系统性偏离。
- `report.md` 必须分开说明 accuracy gain、calibration quality 和 fixed-FDR recall 是否同时成立；如果只提升 accuracy 但 calibration 变差，不能 claim 可靠 q-value。

### Stage 4: 第二模型验证

目标：

- 验证 CalibNovo pipeline 不只是 InstaNovo-specific postprocessor。
- 至少接入一个第二 de novo 模型的小规模 Top-K 输出。

输入：

- 第二模型 Top-K prediction output
- reference peptide / PSM annotation
- spectrum metadata

输出：

- `research/calibnovo/artifacts/stage4_second_model/candidate_table.parquet`
- `research/calibnovo/artifacts/stage4_second_model/reranking_metrics.json`
- `research/calibnovo/artifacts/stage4_second_model/calibration_metrics.json`
- `research/calibnovo/artifacts/stage4_second_model/report.md`
- `research/calibnovo/artifacts/stage4_second_model/issues.md`
- `research/calibnovo/artifacts/stage4_second_model/run.log`

关键文件：

- `research/calibnovo/configs/casanovo_topk.yaml`
- `research/calibnovo/data/normalize_model_outputs.py`
- `research/calibnovo/scripts/stage4_second_model.py`

最低公共字段：

```text
rank
score
sequence
mass error
charge
length
```

成功标准：

- 同一套 candidate table schema 可以处理第二模型输出。
- 在第二模型上仍能观察到 reranking 或 calibration gain。
- 如果第二模型字段不足，必须在 `issues.md` 中记录缺失字段和 fallback。
- Stage 4 未完成或结果为负时，任何对外结论必须降级为 `InstaNovo-specific postprocessor evidence`，不能 claim `model-agnostic`。

### Stage 5: RT / MS2 expensive evidence

目标：

- 验证昂贵证据本身是否对 reranking 有收益。
- 先做 always-all-evidence，不直接做 adaptive routing。

输入：

- Stage 2 / Stage 3 candidates
- RT predictor output
- MS2 predictor or fragment evidence output

输出：

- `research/calibnovo/artifacts/stage5_evidence/evidence_features.parquet`
- `research/calibnovo/artifacts/stage5_evidence/full_evidence_metrics.json`
- `research/calibnovo/artifacts/stage5_evidence/report.md`
- `research/calibnovo/artifacts/stage5_evidence/issues.md`
- `research/calibnovo/artifacts/stage5_evidence/run.log`

关键文件：

- `research/calibnovo/features/rt_features.py`
- `research/calibnovo/features/ms2_features.py`
- `research/calibnovo/models/listwise_reranker.py`
- `research/calibnovo/eval/cost_metrics.py`
- `research/calibnovo/scripts/stage5_evidence_fusion.py`

核心指标：

```text
cheap only recall
full evidence recall
Recall @ 1% FDR
Recall @ 5% FDR
average wall-clock time per spectrum
```

成功标准：

- full evidence 明显优于 cheap only。
- 证据调用成本被量化，而不是只报告 accuracy。

### Stage 6: adaptive routing

目标：

- 只对 ambiguous spectra 调用 expensive evidence。
- 在接近 full evidence 效果的同时降低 evidence call ratio。

输入：

- Stage 3 calibrated candidates
- Stage 5 evidence features and metrics

输出：

- `research/calibnovo/artifacts/stage6_routing/routed_candidates.parquet`
- `research/calibnovo/artifacts/stage6_routing/routing_metrics.json`
- `research/calibnovo/artifacts/stage6_routing/report.md`
- `research/calibnovo/artifacts/stage6_routing/issues.md`
- `research/calibnovo/artifacts/stage6_routing/run.log`

关键文件：

- `research/calibnovo/models/router.py`
- `research/calibnovo/eval/cost_metrics.py`
- `research/calibnovo/scripts/stage6_adaptive_routing.py`

核心路径：

```text
Easy accept  -> accept cheap reranker result
Easy reject  -> reject / low-confidence
Ambiguous    -> call RT / MS2 evidence
```

核心指标：

```text
evidence call ratio
Recall @ 1% FDR
Recall @ 5% FDR
cost-normalized recall
recall gain per expensive call
average wall-clock time per spectrum
```

成功标准：

- adaptive routing 接近 always-all-evidence 的 fixed-FDR recall。
- evidence call ratio 明显低于 always-all-evidence。
- router 决策规则可复现、可解释。

### Stage 7: phosphopeptide case study

目标：

- 在 phosphopeptide / multi-STY / site-isomer subset 上验证候选集分歧和证据调用的价值。
- 作为 case study，不作为 CalibNovo 框架成立的唯一前提。

输入：

- phosphopeptide subset
- site-level reference if available
- neutral loss / site-determining ion evidence if available

输出：

- `research/calibnovo/artifacts/stage7_phosphopeptide/phospho_metrics.json`
- `research/calibnovo/artifacts/stage7_phosphopeptide/site_case_study.csv`
- `research/calibnovo/artifacts/stage7_phosphopeptide/report.md`
- `research/calibnovo/artifacts/stage7_phosphopeptide/issues.md`
- `research/calibnovo/artifacts/stage7_phosphopeptide/run.log`

关键文件：

- `research/calibnovo/features/phosphosite_features.py`
- `research/calibnovo/eval/phosphosite_metrics.py`
- `research/calibnovo/scripts/stage7_phosphopeptide_case_study.py`

核心指标：

```text
modified-peptide accuracy
site-isomer reranking gain
site-level confidence ECE
site-level q-value proxy
empirical site localization error
```

成功标准：

- 只使用 `site-level confidence`、`site-level q-value proxy`、`empirical site localization error` 等谨慎表述。
- 没有严格 site-level target-decoy 设计时，不 claim strict FLR control。

## 停止条件

### Stage 1 stop

如果出现以下情况，停止 reranker 扩展：

```text
Top-K oracle recall 与 raw top-1 接近
正确候选很少出现在 rank > 1
错误主要来自 correct candidate 不在 Top-K
```

后续方向改为：

- 扩大 beam / Top-K 覆盖分析
- decoder 输出质量分析
- 数据标签质量回查

### Stage 2 stop

如果出现以下情况，停止复杂 reranker 扩展：

```text
candidate-set-aware features 不优于 raw score reranking
candidate-set-aware features 不优于 pointwise baseline
setwise / consensus features ablation 没有贡献
```

后续方向改为：

- 保留最简单 baseline
- 回查特征定义是否泄漏或无效
- 回查 Stage 1 oracle gap 是否集中在不可区分样本

### Stage 3 stop

如果出现以下情况，停止 q-value claim：

```text
accuracy 提升但 calibration 明显变差
q-value 与 empirical FDR 系统性偏离
Recall @ fixed FDR 不优于 raw confidence / pointwise calibration
```

后续方向改为：

- 回查 calibration split
- 回查 probability calibration method
- 只报告 reranking gain，不报告可靠 q-value

### Stage 5 stop

如果出现以下情况，不做 adaptive routing：

```text
always-all-evidence 相对 cheap only 无明显收益
RT / MS2 evidence 不稳定或缺失严重
证据调用成本无法量化
```

后续方向改为：

- 只保留 cheap reranker + calibration 主线
- 将 evidence fusion 写成负结果或后续工作

### Stage 7 stop

如果出现以下情况，不 claim phosphosite-level strong conclusion：

```text
没有可靠 site-level reference
site-isomer subset 太小
没有严格 target-decoy site-level 设计
```

后续表述限制为：

- case study
- site-level confidence
- q-value proxy
- empirical localization error

## 测试方法

### Schema tests

验证 candidate table：

- 必需字段存在。
- 字段类型稳定。
- 同一 `spectrum_id` 内 `candidate_rank` 唯一。
- 每个 `spectrum_id` 至少有一个 candidate。
- 缺失字段会 fail loud 或记录到 `issues.md`。

### Label tests

验证 label builder：

- `candidate_sequence == reference_sequence` 时 `y_correct = 1`。
- I/L 合并规则可配置且有测试覆盖。
- 修饰是否纳入匹配必须由配置决定。
- reference 缺失时不能静默标成 incorrect。

### Split tests

验证数据切分：

- random split 只允许用于快速调试，不能作为主结果。
- 主结果至少需要 `peptide-disjoint`；有 `project_id` 时还必须报告 `project-disjoint`。
- 如果缺少 `project_id`，必须在 `issues.md` 和 `report.md` 中说明无法做 `project-disjoint` 的原因。
- Stage 4 必须保留 `model-transfer` 记录：训练模型、测试模型、公共字段 fallback、不可用字段。
- phosphopeptide case study 如果涉及 site 泛化，必须单独说明是否具备 `site-disjoint` 条件。

### Metric tests

验证评估指标：

- `raw top-1 accuracy`
- `Top-K oracle recall`
- `MRR`
- `NDCG`
- `oracle gap closure`
- q-value 单调性
- empirical FDR tracking

### Feature tests

验证 feature extraction：

- pointwise features 只依赖当前 candidate。
- relative / setwise / consensus features 只在同一 `spectrum_id` 内计算。
- 不允许跨 `spectrum_id` 泄漏。
- rank、score delta、entropy、pairwise distance 在手写 fixture 上可解释。

### Routing tests

验证 router：

- high confidence + large margin 进入 easy accept。
- low confidence 进入 easy reject。
- small margin / high disagreement 进入 ambiguous。
- evidence call ratio 计算正确。

### 推荐命令

```bash
uv run pytest research/calibnovo -q
uv run ruff check research/calibnovo
```

如果阶段代码尚未存在，不能把测试缺失说成测试通过；必须在 `report.md` 中写明当前只完成文档或结构，尚未实现测试。

## 验证更改/进展有效性方法

每个阶段必须产出：

- `report.md`
- `issues.md`
- `run.log`
- 该阶段核心 metrics 文件

每次实验必须记录：

```text
config
input path
output path
git commit
command
start time
end time
key metrics
failed or skipped steps
```

进展有效性不看“是否写了代码”，只看是否回答了阶段问题。

### Stage 0 validity

必须能回答：

```text
candidate table 是否可复现构建？
schema 是否稳定？
labels 是否可追溯？
project_id 是否真实存在；如果不存在，fallback 是否已记录？
后续主结果能否支持 peptide-disjoint / project-disjoint split？
```

### Stage 1 validity

必须能回答：

```text
Top-K 里是否有可救回候选？
oracle gap 有多大？
正确候选主要落在哪些 rank？
是否值得继续做 reranker？
```

### Stage 2 validity

必须能回答：

```text
reranker 是否超过 baseline？
setwise / consensus features 是否有实际贡献？
提升是否来自合法信息，而不是数据泄漏？
```

### Stage 3 validity

必须能回答：

```text
calibration 是否支持 fixed-FDR recall？
q-value 是否和 empirical FDR 一致？
accuracy gain 是否以 calibration 变差为代价？
```

### Stage 4 validity

必须能回答：

```text
同一 pipeline 是否能处理第二模型？
第二模型上是否仍有 reranking / calibration gain？
model-agnostic claim 是否有证据支撑？
如果第二模型结果为负，结论是否已降级，且没有保留过度 claim？
```

### Stage 5 validity

必须能回答：

```text
expensive evidence 是否值得调用？
收益是否超过成本？
哪些 ambiguous spectra 从 evidence 中受益？
```

### Stage 6 validity

必须能回答：

```text
routing 是否以更低 call ratio 接近 full evidence？
easy accept / reject / ambiguous 的规则是否稳定？
cost-normalized recall 是否优于 always-all-evidence？
```

### Stage 7 validity

必须能回答：

```text
phosphopeptide subset 是否展示了额外价值？
site-level reference 是否足以支持当前表述？
是否避免了 strict FLR control 的过度 claim？
```

任何阶段如果不能回答对应问题，不能进入下一阶段；必须先补实验、补日志、补报告，或触发停止条件。
