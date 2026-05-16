# AGENTS.md for `research/calibnovo`

## 研究边界

- 本目录用于 CalibNovo 研究验证：模型无关 Top-K 候选集重排序、校准、错误率估计和自适应证据调用。
- 不在本目录内修改 InstaNovo 主包逻辑；如需调用 InstaNovo，只通过脚本或配置读取其推理输出。
- 第一阶段目标是验证 `Top-K oracle recall` 是否显著高于 `raw top-1`，再决定是否继续训练重排序器。

## 目录约定

```text
configs/     实验配置，按阶段和模型命名
data/        数据清单、候选表构建、标签构建、切分脚本
features/    pointwise / setwise / evidence 特征提取
models/      reranker、calibrator、router 训练与推理代码
eval/        oracle gap、重排序、校准、错误率、成本指标
scripts/     可复现实验入口脚本
notebooks/   只放探索和作图，不作为主实验入口
artifacts/   本地实验产物，默认不提交大文件
docs/        研究说明、实验记录、方法设计
```

## 命名约定

- 阶段脚本使用 `stageN_<purpose>.py` 或 `stageN_<purpose>.sh`，例如 `stage1_oracle_gap.py`。
- 中间表优先使用 `.parquet`；报告性结果可使用 `.csv` / `.json` / `.md`。
- 模型名进入文件名时统一小写，例如 `instanovo_topk.yaml`、`casanovo_topk.yaml`。

## 实验顺序

1. 导出并统一 Top-K candidate table。
2. 构建 `y_correct` 和必要的扩展标签。
3. 计算 raw top-1 与 Top-K oracle gap。
4. 训练 cheap candidate-set reranker。
5. 做 calibration 和 q-value。
6. 接入第二个 de novo 模型验证 model-agnostic。
7. 接入 RT / MS2 等昂贵证据。
8. 做 phosphopeptide / phosphosite case study。
9. 做 adaptive routing。

## 长任务执行约定

- 遇到预计运行时间较长的实验、推理、训练或批处理任务，先让命令具备可观察进度：优先使用脚本自带进度、日志文件、batch counter、ETA 或周期性 artifact 写入。
- 如果任务本身没有进度输出，先补最小可复现的日志/进度输出，或用外层命令记录时间和日志路径；不要直接启动长时间静默任务。
- 启动长任务前，明确告诉用户需要等待的完整命令、预期输出位置、如何判断完成或失败。
- 长任务启动后，默认不频繁轮询；除非用户要求 agent 继续监控，否则把等待交给用户。
- 如果用户要求检查进度，按用户指定频率检查；没有指定时，采用低频检查，避免刷屏。

## 汇报约束

- 论文主线始终是 candidate-set-aware reranking。
- Calibration 是第二贡献，不要写成唯一核心。
- Adaptive evidence allocation 是系统增强，不要喧宾夺主。
- Phosphopeptide 是重点 case study，不是框架成立的唯一前提。
- 在没有严格 site-level target-decoy 设计前，只使用 `site-level confidence`、`site-level q-value proxy`、`empirical site localization error` 等谨慎表述。
