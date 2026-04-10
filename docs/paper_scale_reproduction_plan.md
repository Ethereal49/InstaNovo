# 论文级复现实验执行清单

## 目标

本文档用于把当前项目推进到更接近 InstaNovo 论文口径的训练与评测流程。

这里的“论文级”不是指一次小规模消融，而是尽量满足下面 4 个条件：

1. 使用接近 HC-PT 量级的数据规模。
2. 使用正式训练入口，而不是仅靠简化 benchmark 脚本。
3. 使用更接近论文的解码与评测方式，例如 knapsack beam 和 5% FDR。
4. 在完整验证集或测试集上汇总 peptide/AA 指标，而不只看 token accuracy。

## 当前起点

当前仓库已经具备继续推进所需的基础实现：

- 特征融合与质量约束主实现：
  `instanovo/transformer/model.py`
- 理化特征表：
  `instanovo/utils/residue_features.py`
- 研究配置：
  `instanovo/configs/model/instanovo_feature_fusion_research.yaml`
- 推理配置：
  `instanovo/configs/inference/instanovo_feature_fusion_research.yaml`
- 更接近论文口径的解码评估脚本：
  `instanovo/scripts/evaluate_ms_proteometools_decoding.py`

另外，本轮已经补充了公开全量训练配置：

- 数据配置：
  `instanovo/configs/dataset/ms_proteometools_full.yaml`
- 全量公开集训练配置：
  `instanovo/configs/instanovo_feature_fusion_public_full.yaml`
- 适配当前机器的 8M 级模型配置：
  `instanovo/configs/model/instanovo_feature_fusion_public_8m.yaml`

## 资源要求

### 最低建议

- GPU:
  至少 1 张 NVIDIA CUDA GPU，建议显存 `24GB+`
- 系统内存:
  建议 `64GB+`
- 本地磁盘:
  建议至少 `150GB` 可用空间
- 训练时长:
  预留至少 `1-3` 天

### 不推荐的环境

以下环境不适合作为论文级复现实验主机：

- 仅 `MPS`，无 `CUDA`
- `16GB` 统一内存
- 不稳定的公网下载链路

这种环境适合做：

- 小规模消融
- smoke test
- 配置验证
- 脚本联调

不适合做：

- 长时正式训练
- 多 seed 大规模验证
- 全量数据正式 benchmark

## 数据准备

### 1. 下载公开全量 ms_proteometools

公开 `ms_proteometools` 的完整 split 规模约为：

- train: `2,132,847`
- validation: `257,187`
- test: `265,369`

如果训练机网络允许，建议直接下载 Hugging Face parquet 原文件到：

```bash
mkdir -p data/ms_proteometools_full/train data/ms_proteometools_full/validation data/ms_proteometools_full/test

for i in 0 1 2 3 4 5 6; do
  curl -L --fail --retry 5 --retry-delay 5 \
    "https://huggingface.co/datasets/InstaDeepAI/ms_proteometools/resolve/refs%2Fconvert%2Fparquet/default/train/000${i}.parquet" \
    -o "data/ms_proteometools_full/train/000${i}.parquet"
done

curl -L --fail --retry 5 --retry-delay 5 \
  "https://huggingface.co/datasets/InstaDeepAI/ms_proteometools/resolve/refs%2Fconvert%2Fparquet/default/validation/0000.parquet" \
  -o data/ms_proteometools_full/validation/0000.parquet

curl -L --fail --retry 5 --retry-delay 5 \
  "https://huggingface.co/datasets/InstaDeepAI/ms_proteometools/resolve/refs%2Fconvert%2Fparquet/default/test/0000.parquet" \
  -o data/ms_proteometools_full/test/0000.parquet
```

### 2. 验证文件是否齐全

```bash
ls -lh data/ms_proteometools_full/train
ls -lh data/ms_proteometools_full/validation
ls -lh data/ms_proteometools_full/test
```

预期：

- `train` 下有 `0000.parquet` 到 `0006.parquet`
- `validation` 下有 `0000.parquet`
- `test` 下有 `0000.parquet`

## 训练策略

## 路线 A：先做公开全量从零训练

适合场景：

- 没有现成 checkpoint
- 想先验证当前增强方案在公开全量数据上的学习趋势

建议先从较小但可跑通的 `8M` 级模型开始：

```bash
UV_CACHE_DIR=/tmp/uv-cache uv run python -m instanovo.transformer.train \
  --config-name instanovo_feature_fusion_public_full
```

该配置的特点：

- 使用 `ms_proteometools_full`
- 启用 `mass_constraint + residue_features + prefix_features`
- 使用更适合当前中等算力环境的 `8M` 级模型配置
- 默认只对验证集采样 `10%`，减少正式训练前期验证成本

### 推荐第一阶段目标

先不要追求一次到论文最终精度，先看下面这些是否成立：

1. 训练能稳定跑过 sanity validation。
2. `valid_loss` 明显下降。
3. `aa_prec`、`aa_recall`、`pep_recall` 比当前小规模实验明显更高。
4. checkpoint 能正常保存与恢复。

## 路线 B：从官方预训练模型继续微调

适合场景：

- 想更快逼近论文数字
- 想把“训练预算差距”缩小到最少

推荐做法：

1. 先下载官方 transformer checkpoint：

```bash
UV_CACHE_DIR=/tmp/uv-cache uv run python - <<'PY'
from instanovo.transformer.model import InstaNovo
InstaNovo.from_pretrained("instanovo-v1.2.0")
PY
```

2. 确认缓存文件存在：

```bash
ls -lh ~/.cache/instanovo
```

3. 在训练命令中增加恢复路径：

```bash
UV_CACHE_DIR=/tmp/uv-cache uv run python -m instanovo.transformer.train \
  --config-name instanovo_feature_fusion_public_full \
  resume_checkpoint_path="$HOME/.cache/instanovo/instanovo-v1.2.0.ckpt"
```

注意：

- 如果模型维度与 checkpoint 不一致，就不能直接载入。
- 因此这条路线更适合和官方模型结构保持一致时使用。
- 如果使用更小模型，则需要从零训练。

## 评测策略

### 第一层：训练期验证

优先看训练器自带的指标：

- `valid_loss`
- `aa_er`
- `aa_prec`
- `aa_recall`
- `pep_recall`

只有当这些指标已经明显好于当前小规模结果时，才值得继续进入正式解码评测。

### 第二层：解码级评测

使用脚本：

`instanovo/scripts/evaluate_ms_proteometools_decoding.py`

建议从较小 `decode_limit` 开始验证流程：

```bash
UV_CACHE_DIR=/tmp/uv-cache uv run python -m instanovo.scripts.evaluate_ms_proteometools_decoding \
  --data-dir data/ms_proteometools_xlarge \
  --output-dir artifacts/ms_proteometools_xlarge_decoding_eval_paperish \
  --steps 320 \
  --batch-size 64 \
  --decode-limit 256 \
  --device auto \
  --dim-model 96 \
  --num-heads 8 \
  --num-layers 2 \
  --learning-rate 1e-4 \
  --mass-constraint-strength 4.0 \
  --mass-constraint-tolerance 0.5 \
  --residue-feature-set mass_charge \
  --configs baseline mass_constraint residue_and_prefix_features_mass_constraint \
  --decoder-types greedy beam knapsack_beam \
  --beam-size 5
```

后续正式运行时，把：

- `data-dir`
- `steps`
- `dim-model`
- `num-heads`
- `num-layers`
- `decode-limit`

替换成真正训练完成后的配置。

### 第三层：5% FDR

如果要更接近论文，需要重点看：

- `fdr_recall_5`
- `fdr_threshold_5`
- `pep_recall`
- `aa_prec`
- `aa_recall`

只有在 `5% FDR` 下的 peptide-level recall 也明显抬升，才算真正逼近论文主结果口径。

## 建议的执行顺序

推荐按下面顺序推进：

1. 在训练机上完成公开全量 parquet 下载。
2. 先用 `instanovo_feature_fusion_public_full` 跑一轮从零训练，确认流程稳定。
3. 如果训练时间过长，再切换到“官方预训练模型继续微调”路线。
4. 先看训练期验证指标，再做解码级评测。
5. 最后再跑 knapsack + 5% FDR 的正式评测。

## 达标标准

要说“已经逼近论文级目标”，建议至少满足：

1. 数据规模达到公开全量级别，而不是小子集。
2. 模型训练不是几百步，而是完成正式训练阶段。
3. 解码级指标已经在完整验证集或测试集上计算。
4. 已经包含 `5% FDR` 口径结果。

如果只满足前两条，还不能说达到论文目标；最多只能说“训练规模已经接近论文”。

## 最务实的建议

如果你的目标是尽快判断当前创新值不值得继续投算力，最推荐的实际路线是：

1. 先在 CUDA 训练机上跑公开全量训练。
2. 不要一开始就追 `2,500,000` steps，先看前 `10k-50k` steps 的趋势。
3. 如果趋势明显优于当前小规模结果，再继续拉长训练。
4. 如果趋势仍然不明显，再考虑是否改回“官方预训练模型微调”路线。

这条路线最省时间，也最容易尽快知道当前方案是否真的有论文级潜力。
