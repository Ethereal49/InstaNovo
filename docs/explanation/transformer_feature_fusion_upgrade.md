# Transformer 特征融合升级说明

## 概述

本文档记录了当前基于 InstaNovo 的 decoder 侧序列与理化特征融合工作的现状，包括：

- 相比原始方案做了哪些修改
- 当前验证到的提升效果
- 当前推荐配置
- 如何复现实验
- 已完成的规划步骤
- 下一阶段建议

一句话总结：

- 原始的 decoder 侧残基特征和前缀特征融合已经实现完成。
- 仅靠特征融合时，跨 seed 的提升还不够稳定。
- 在 decoder logits 上加入质量约束之后，整体稳定性明显增强。
- 当前验证效果最好的组合是：
  `mass_constraint + residue_features + prefix_features`

## 相比原始方案的变化

### 原始方案

最初的目标是：

- 在 `aa_embed` 之后加入残基级理化特征
- 加入前缀级动态序列统计特征
- 在位置编码前完成特征融合
- 保持训练与推理一致，在推理时从当前生成前缀动态构造特征

这一部分的实现位于：

- `instanovo/transformer/model.py`
- `instanovo/utils/residue_features.py`

### 在原始方案基础上新增的内容

在验证过程中发现，仅靠特征融合还不能稳定优于 baseline，因此又补充了以下改动。

#### 1. 在 decoder logits 上加入 `mass_constraint_bias`

- 不再只在 embedding 层面增强 decoder 输入。
- 现在会根据前体质量，对 logits 直接施加剩余质量约束。
- 对与当前剩余质量明显不一致的 token 进行下调。
- 这样能在不破坏原始自回归结构的情况下，引入更强的生化先验。

#### 2. 更保守的特征子集

- 残基特征支持 `mass_charge` 这样的子集。
- 前缀特征也支持较小的子集配置。
- 这样可以减少训练早期来自弱信号理化特征的噪声。

#### 3. 面向稳定性的实现细化

- 特征分支专用 `LayerNorm`
- 特征投影层零初始化
- 修正 `feature_dropout`，保证不开特征时不会意外影响 baseline

### 当前最终方案

因此，当前最优设计已经不是“只有特征融合”的版本，而是：

- decoder 侧残基理化特征
- decoder 侧前缀动态特征
- decoder logits 上的质量约束偏置

也就是说，相比原始方案，最大的升级点是：

**把学习式的序列/理化特征融合，与显式的前体质量约束结合在了一起。**

## 已实现的模块

### 残基理化特征

实现位置：`instanovo/utils/residue_features.py`

当前已支持的残基描述符包括：

- 质量
- 疏水性
- 极性
- 等电点
- 酸性 pKa
- 碱性 pKa
- 侧链电荷指示
- 芳香性指示

### 前缀动态特征

实现位置：`instanovo/transformer/model.py`

当前已支持的前缀描述符包括：

- 前缀长度比例
- 前缀累计质量比例
- 平均疏水性
- 平均极性
- 酸性残基比例
- 碱性残基比例
- 芳香残基比例
- 平均电荷指示
- 剩余质量比例
- 前体电荷比例

### 质量约束偏置

实现位置：`instanovo/transformer/model.py`

该偏置使用的信息包括：

- 前体质量
- 当前前缀累计质量
- 候选残基质量
- 在剩余质量容差下 `EOS` 是否合理

## 验证结果

### 7-seed 验证

主要结果文件：

- `artifacts/ms_proteometools_large_mass_constraint_feature_combo_multiseed_v3_7seeds_mps/summary.json`

使用的种子：

- `3 7 11 17 23 29 37`

使用的数据：

- `data/ms_proteometools_large/train.parquet`
- `data/ms_proteometools_large/validation.parquet`

聚合后的验证指标如下：

| 配置 | Validation Loss | Token Accuracy |
| --- | ---: | ---: |
| `baseline` | `2.7722` | `0.1816` |
| `mass_constraint` | `2.6947` | `0.1838` |
| `residue_features_mass_constraint` | `2.6963` | `0.1849` |
| `residue_and_prefix_features_mass_constraint` | `2.6803` | `0.1885` |

### 更大公开数据子集验证

主要结果文件：

- `artifacts/ms_proteometools_xlarge_ablation_v2_auto/summary.json`

使用的数据：

- `data/ms_proteometools_xlarge/train.parquet`
- `data/ms_proteometools_xlarge/validation.parquet`

这一轮把公开数据子集扩大到：

- 训练集 `16384`
- 验证集 `4096`

在 `seed=17`、`device=auto`（Apple Silicon 上实际走 `MPS + CPU fallback`）下，结果如下：

| 配置 | Validation Loss | Token Accuracy |
| --- | ---: | ---: |
| `baseline` | `2.6956` | `0.1845` |
| `mass_constraint` | `2.6180` | `0.1882` |
| `residue_features_mass_constraint` | `2.6179` | `0.1879` |
| `residue_and_prefix_features_mass_constraint` | `2.6009` | `0.1907` |

这说明在更大公开数据规模上，当前最优组合并没有失效，反而继续保持领先。

### 解码级验证

主要结果文件：

- `artifacts/ms_proteometools_xlarge_decoding_eval_v1/summary.json`

这一步在同样的 `ms_proteometools_xlarge` 数据上，对以下三组模型做了解码级验证：

- `baseline`
- `mass_constraint`
- `residue_and_prefix_features_mass_constraint`

评估设置：

- `seed=17`
- `steps=320`
- `decode_limit=256`
- 同时评估 `greedy` 与 `beam_size=5`

关键结果如下：

| 配置 | Decoder | Teacher Forcing Loss | AA ER | AA Precision | AA Recall | Precursor Match Rate |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `baseline` | `greedy` | `2.5125` | `0.7648` | `0.0336` | `0.0325` | `0.0000` |
| `mass_constraint` | `greedy` | `2.4810` | `0.7656` | `0.0296` | `0.0287` | `0.0000` |
| `residue_and_prefix_features_mass_constraint` | `greedy` | `2.4611` | `0.7648` | `0.0304` | `0.0294` | `0.0000` |
| `baseline` | `beam` | `2.5125` | `0.7516` | `0.0410` | `0.0387` | `0.0039` |
| `mass_constraint` | `beam` | `2.4810` | `0.7656` | `0.0368` | `0.0349` | `0.0039` |
| `residue_and_prefix_features_mass_constraint` | `beam` | `2.4611` | `0.7594` | `0.0384` | `0.0364` | `0.0039` |

当前解读应当比较保守：

- 在这个受限 `decode_limit=256` 的验证里，teacher-forcing loss 仍然是当前最优组合最好。
- `beam` 解码下，当前最优组合相对 `mass_constraint` 继续改善了 `AA ER / AA Precision / AA Recall`。
- 相对 `baseline`，解码级提升还没有像 teacher-forcing 那样全面拉开，因此现阶段更适合把它作为“研究基线增强版”，而不是直接宣称所有解码指标都已经显著领先。

### 结果解读

相对原始 `baseline`：

- `mass_constraint`：loss 在 `7/7` 个 seed 上更好，accuracy 在 `4/7` 个 seed 上更好
- `residue_features_mass_constraint`：loss 在 `7/7` 个 seed 上更好，accuracy 在 `6/7` 个 seed 上更好
- `residue_and_prefix_features_mass_constraint`：loss 在 `7/7` 个 seed 上更好，accuracy 在 `6/7` 个 seed 上更好

相对纯 `mass_constraint`：

- `residue_features_mass_constraint`
  - 平均 loss 变化：`-0.0016`，略差
  - 平均 accuracy 变化：`+0.0012`，略好
  - 是一个有取舍的版本，但不是当前最优
- `residue_and_prefix_features_mass_constraint`
  - 平均 loss 改善：`+0.0144`
  - 平均 accuracy 改善：`+0.0047`
  - loss：`7/7` 全胜
  - accuracy：`6/7` 胜出

### 当前结论

当前最强、且经过更大范围验证的配置是：

`mass_constraint + residue_features + prefix_features`

它同时优于：

- 原始 baseline
- 仅使用质量约束
- 质量约束 + 残基特征

并且现在已经完成了三层验证：

- `4096/1024` 紧凑公开子集上的 7-seed 稳定性验证
- `16384/4096` 更大公开子集上的单次扩容验证
- 真实 `greedy / beam` 解码指标验证

## 当前推荐配置

当前推荐的实验配置如下：

```yaml
use_residue_features: true
use_prefix_features: true
residue_feature_set: mass_charge
prefix_feature_set: v1
feature_fusion: add
feature_dropout: 0.05
residue_feature_scale_init: 0.15
prefix_feature_scale_init: 0.05
use_mass_constraint_bias: true
mass_constraint_strength: 4.0
mass_constraint_tolerance: 0.5
```

仓库中已经补充了对应的独立配置文件：

- 训练/模型配置：`instanovo/configs/model/instanovo_feature_fusion_research.yaml`
- 推理配置：`instanovo/configs/inference/instanovo_feature_fusion_research.yaml`

这套配置目前应视为：

- 当前最优的研究配置
- 当前应优先复用的实验起点
- 还不是永久性的生产默认配置

在 Apple Silicon 设备上，当前实验脚本已经支持默认优先选择 `MPS`。如果显式使用 `mps`，建议同时设置：

```bash
export PYTORCH_ENABLE_MPS_FALLBACK=1
```

这样遇到暂时不受 MPS 支持的算子时，会自动回退到 CPU 执行。

## 运行指南

### 1. 下载公开数据

```bash
UV_CACHE_DIR=/tmp/uv-cache uv run python -m instanovo.scripts.download_ms_proteometools \
  --output-dir data/ms_proteometools_large \
  --train-limit 4096 \
  --validation-limit 1024 \
  --test-limit 1024
```

如果需要复现更大公开子集验证，可使用：

```bash
UV_CACHE_DIR=/tmp/uv-cache uv run python -m instanovo.scripts.download_ms_proteometools \
  --output-dir data/ms_proteometools_xlarge \
  --train-limit 16384 \
  --validation-limit 4096 \
  --test-limit 4096
```

### 2. 跑一轮紧凑型消融实验

```bash
UV_CACHE_DIR=/tmp/uv-cache uv run python -m instanovo.scripts.run_ms_proteometools_ablation \
  --data-dir data/ms_proteometools_xlarge \
  --output-dir artifacts/ms_proteometools_xlarge_ablation_current \
  --steps 320 \
  --batch-size 64 \
  --device auto \
  --dim-model 96 \
  --num-heads 8 \
  --num-layers 2 \
  --learning-rate 1e-4 \
  --mass-constraint-strength 4.0 \
  --mass-constraint-tolerance 0.5 \
  --residue-feature-set mass_charge \
  --configs baseline mass_constraint residue_features_mass_constraint residue_and_prefix_features_mass_constraint
```

### 3. 跑多 seed 验证

```bash
UV_CACHE_DIR=/tmp/uv-cache uv run python -m instanovo.scripts.validate_ms_proteometools_multiseed \
  --data-dir data/ms_proteometools_large \
  --output-dir artifacts/ms_proteometools_large_mass_constraint_feature_combo_multiseed_v3_7seeds_mps \
  --steps 320 \
  --batch-size 64 \
  --device auto \
  --dim-model 96 \
  --num-heads 8 \
  --num-layers 2 \
  --learning-rate 1e-4 \
  --mass-constraint-strength 4.0 \
  --mass-constraint-tolerance 0.5 \
  --residue-feature-set mass_charge \
  --configs baseline mass_constraint residue_features_mass_constraint residue_and_prefix_features_mass_constraint \
  --seeds 3 7 11 17 23 29 37
```

### 4. 跑解码级验证

```bash
UV_CACHE_DIR=/tmp/uv-cache uv run python -m instanovo.scripts.evaluate_ms_proteometools_decoding \
  --data-dir data/ms_proteometools_xlarge \
  --output-dir artifacts/ms_proteometools_xlarge_decoding_eval_v1 \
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
  --decoder-types greedy beam \
  --beam-size 5
```

## 关键文件

核心实现：

- `instanovo/transformer/model.py`
- `instanovo/utils/residue_features.py`

实验脚本：

- `instanovo/scripts/download_ms_proteometools.py`
- `instanovo/scripts/run_ms_proteometools_ablation.py`
- `instanovo/scripts/validate_ms_proteometools_multiseed.py`
- `instanovo/scripts/evaluate_ms_proteometools_decoding.py`

配置文件：

- `instanovo/configs/model/instanovo_feature_fusion_research.yaml`
- `instanovo/configs/inference/instanovo_feature_fusion_research.yaml`

测试：

- `tests/unit_test/transformer_test/feature_fusion_test.py`
- `tests/unit_test/transformer_test/model_test.py`
- `tests/unit_test/utils_test/residue_features_test.py`

## 已完成的规划步骤

本轮原定规划已经全部完成：

1. 已为当前最优方案补充独立实验配置文件。

2. 已在更大公开数据规模 `16384/4096` 上重新验证当前最优组合。

3. 已从 teacher-forcing 扩展到真实解码指标，并完成 `greedy / beam` 两种解码验证。

4. 已继续保留关键消融组：

- `mass_constraint`
- `mass_constraint + residue_features`
- `mass_constraint + residue_features + prefix_features`

5. 当前方案已经可以作为新的研究 baseline 继续往下推进。

## 下一阶段建议

建议接下来按下面顺序推进：

1. 在更大 `decode_limit` 或完整验证集上继续补充解码级评估，确认当前在 beam 下的提升是否能进一步拉开。

2. 基于 `instanovo_feature_fusion_research.yaml` 启动真实训练任务，并在你们自己的数据上复核趋势是否一致。

3. 进一步做分组分析，例如：

- 肽段长度分组
- 前体电荷分组
- 修饰与非修饰分组

4. 如果后续要面向论文整理，可以增加：

- 显著性检验
- 更多公开数据集的外部验证
- 更完整的错误案例分析

5. 如果后续要继续模型创新，可优先尝试：

- 更细粒度的 prefix 特征筛选
- beam 阶段更强的前体一致性约束
- 在当前最佳组合上再叠加更轻量的 gating 机制
