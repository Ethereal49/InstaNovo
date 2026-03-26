# 教程：理解 InstaNovo 所需的基础知识

这篇教程面向这样一类读者：你已经具备 Python 基础，也接触过一些常见的深度学习概念，但对蛋白组学、串联质谱，或者 `_de novo_` 肽段测序还不熟悉。

这篇文档的目标，不是一次性把你变成蛋白组学专家，而是帮你建立足够的领域和工程背景，让你能理解 InstaNovo 在解决什么问题、项目为什么这样组织，以及当你想读代码、跑实验、训练模型时，下一步该看哪里。

读完之后，你应该能回答这些问题：

- InstaNovo 解决的预测问题到底是什么？
- 一张 MS/MS 谱图里包含了哪些信息？
- 为什么 `_de novo_` 测序很难？
- 为什么项目里同时用了 Transformer 和 Diffusion 模型？
- 这些领域概念在代码仓库里分别映射到哪些模块？

## 第一部分：领域背景

### 蛋白质、肽段和氨基酸

蛋白质是由氨基酸组成的大分子。在很多蛋白组学实验里，研究者会先把蛋白质切成更短的片段，这些片段就叫 **肽段（peptides）**，然后再用质谱仪去测这些肽段。

对于 InstaNovo 来说，核心对象通常是一条肽段序列，例如：

```text
PEPTIDE
```

我们的目标，就是从测得的谱图中恢复出这条序列。

开始理解这个任务时，有三个最重要的领域事实：

- 肽段是一个有顺序的氨基酸序列。
- 每种氨基酸都有特征质量。
- 肽段总质量会强烈约束哪些序列是可能的。

最后这一点会贯穿整个代码库。项目里的很多逻辑并不只是“像语言模型一样预测下一个 token”，而是始终在利用质量一致性这个物理约束。

### 质谱仪测量的是什么

在串联质谱（MS/MS）中，仪器会先选中一个肽段离子，称为 **前体离子（precursor ion）**，然后把它打碎成更小的碎片离子。仪器最后记录的是一系列峰，每个峰通常包含：

- 一个 `m/z` 值，也就是质荷比
- 一个强度值，表示信号强弱

这些峰共同组成一张谱图（spectrum）。谱图并不会直接写出肽段序列，而是通过碎片离子的模式，间接编码出序列信息。

在实际建模里，模型还需要前体层面的附加信息：

- 前体 `m/z`
- 前体电荷数
- 由它们推导出的前体质量

这些信息会反复出现在 InstaNovo 的输入流程和输出结果里。

### 为什么碎裂信息可以帮助恢复序列

当一个肽段在不同位置断裂时，会产生对应序列前缀或后缀的碎片离子。如果谱图完美且完整，那么理论上你可以通过峰与峰之间的质量差，去匹配氨基酸质量，进而恢复整条序列。

但真实谱图并不完美：

- 一些本该出现的峰可能缺失
- 一些峰可能是噪声或无关信号
- 不同氨基酸组合可能给出相近的质量
- 修饰会改变残基质量
- 在常见 MS/MS 条件下，异亮氨酸和亮氨酸通常是同质异构的，难以区分

这也是为什么这个任务足够复杂，需要统计模型和搜索算法一起上。

### `m/z`、电荷和前体质量

如果你刚接触质谱，先记住这个最小心智模型就够用了：

- **质量（mass）** 是我们真正关心的化学量
- **电荷（charge）** 表示离子带了多少电
- **`m/z`** 是仪器直接报告的量

两个肽段即使质量相关，只要电荷不同，它们在谱图上的 `m/z` 表现也可能不同。这也是为什么输入管线不能把谱图简单看成一串峰列表，它还必须把前体元数据一起喂给模型和解码器。

### 翻译后修饰

肽段并不总是只由标准氨基酸组成。它们可能带有 **翻译后修饰（PTMs）**，比如氧化、磷酸化等。修饰会改变残基质量，也就会改变哪些序列与测得谱图是相容的。

在实践层面，你不需要在开始使用 InstaNovo 之前就精通 PTM，但至少要知道：

- 修饰会改变序列质量
- 残基词表里可能包含带修饰的残基
- 不同数据集可能用不同方式编码修饰

项目里和这件事相关的资料主要在：

- [Supported Modifications](../reference/modifications.md)
- [`instanovo/utils/residues.py`](https://github.com/instadeepai/InstaNovo/blob/main/instanovo/utils/residues.py)

## 第二部分：`_de novo_` 肽段测序在解决什么问题

### 数据库检索和 `_de novo_` 测序的区别

传统数据库检索的做法，是把谱图和一个已知蛋白数据库中的候选序列去比对。如果目标肽段大概率就在数据库里，而且搜索空间定义明确，这种方法往往很好用。

而 `_de novo_` 肽段测序问的是一个更难的问题：

> 只给你谱图和前体信息，你能不能直接推断出最可能生成这张谱图的肽段序列？

这种能力在下面这些场景里特别有价值：

- 序列不一定存在于参考数据库中
- 样本来自新物种或注释不充分的体系
- 你希望找出数据库中没有覆盖的异常肽段、变体或特殊片段

InstaNovo 就是为这种场景设计的。

### 为什么 `_de novo_` 测序困难

这个任务的歧义来源很多：

- 谱图信息不完整，而且有噪声
- 不同序列可能都能部分解释观测到的证据
- 前体质量虽然能缩小搜索空间，但通常不足以唯一确定序列
- 某些残基仅靠碎片证据很难区分
- 修饰让词表和质量计算都变得更复杂

所以这个任务并不只是“预测下一个氨基酸”，而是“在化学上合理、并且和整个谱图全局一致的候选序列里高效搜索”。

这也是为什么 InstaNovo 不是单纯把一个神经网络端到端跑完，而是把学习模型和显式解码逻辑结合在一起。

### 输入和输出到底是什么

从高层看，InstaNovo 的输入包括：

- 一张谱图：碎片峰的 `m/z` 和强度
- 前体元数据：质量、电荷、`m/z`
- 如果处于评估或训练模式，还会有目标肽段序列

输出则通常包括：

- 预测的肽段序列
- 序列级别的置信度或对数概率
- 可选的 token 级对数概率
- 可选的 beam 候选结果
- 与前体质量一致性相关的信息，以及评估指标

这些结构可以在下面这些实现里看到：

- [`instanovo/common/predictor.py`](https://github.com/instadeepai/InstaNovo/blob/main/instanovo/common/predictor.py)
- [`instanovo/utils/metrics.py`](https://github.com/instadeepai/InstaNovo/blob/main/instanovo/utils/metrics.py)
- [Prediction Output](../reference/prediction_output.md)

### 为什么评估不只是看是否完全匹配

肽段测序的评估通常会同时看多个角度：

- **肽段级准确率**：整条序列是否完全正确
- **氨基酸级 precision / recall**：局部到底对了多少
- **前体匹配**：预测序列的质量是否和测得前体质量一致
- **置信度过滤 / FDR 控制**：如果只保留高置信度结果，还能留下多少正确预测

这件事很重要，因为不同类型的错误严重程度并不一样。一个“几乎正确”的序列和一个“化学上根本不可能”的序列不是一回事；一个能把正确序列排在前面的模型，也远比一个分数排序混乱的模型更有用。

InstaNovo 的指标工具里明确支持这些视角，包括 peptide 和 amino-acid 级的 precision / recall、precursor matching，以及和 FDR 相关的分析：

- [`instanovo/utils/metrics.py`](https://github.com/instadeepai/InstaNovo/blob/main/instanovo/utils/metrics.py)
- [Explanation: InstaNovo Performance](../explanation/performance.md)
- [Winnow: calibrated confidence and FDR control for de novo sequencing](../blog/calibrated-confidence-and-fdr-control-for-de-novo-sequencing.md)

## 第三部分：理解项目需要的机器学习知识

你不需要掌握所有现代生成模型细节，才能有效阅读这个仓库。但下面这些概念最好有实用层面的理解。

### 用 Transformer 做序列生成

基础版 InstaNovo 是一个基于 Transformer 的序列模型。直觉上，它学的是如何把谱图表示映射成肽段序列，并且一个 token 一个 token 地生成。

读代码时，可以把这个模型理解成在回答这样的问题：

> “给定当前谱图，以及目前已经生成的部分序列，下一个最可能的氨基酸 token 是什么？”

这也是为什么解码很重要。模型给出的是候选延续的分数，而解码器负责把这些局部分数组织成完整序列。

相关文件：

- [`instanovo/transformer/model.py`](https://github.com/instadeepai/InstaNovo/blob/main/instanovo/transformer/model.py)
- [`instanovo/transformer/predict.py`](https://github.com/instadeepai/InstaNovo/blob/main/instanovo/transformer/predict.py)
- [`instanovo/inference/interfaces.py`](https://github.com/instadeepai/InstaNovo/blob/main/instanovo/inference/interfaces.py)

### Greedy search、beam search 和 knapsack beam search

模型给出了“下一个 token 的打分”之后，项目仍然需要一种策略，把它们组装成整条序列。

仓库里主要出现这几种解码策略：

- **Greedy search**：每一步都选当前局部最优
- **Beam search**：每一步保留若干条最强的部分候选
- **Knapsack beam search**：在 beam search 上再加入质量约束，让搜索过程更符合化学可行性

这背后有个非常关键的认识：InstaNovo 不只是一个神经网络，而是“神经网络 + 结构化搜索”。

对应代码在：

- [`instanovo/inference/greedy_search.py`](https://github.com/instadeepai/InstaNovo/blob/main/instanovo/inference/greedy_search.py)
- [`instanovo/inference/beam_search.py`](https://github.com/instadeepai/InstaNovo/blob/main/instanovo/inference/beam_search.py)
- [`instanovo/inference/knapsack_beam_search.py`](https://github.com/instadeepai/InstaNovo/blob/main/instanovo/inference/knapsack_beam_search.py)
- [`instanovo/transformer/predict.py`](https://github.com/instadeepai/InstaNovo/blob/main/instanovo/transformer/predict.py)

如果你熟悉语言模型解码，那么这里最大的新增点就是：肽段测序比普通文本生成有更强的物理约束。

### 为什么项目里还需要一个 Diffusion 模型

InstaNovo+ 是一个用于 refinement 的多项式 diffusion 模型。实践上，可以把它理解成：

1. Transformer 先给出一个初始候选序列。
2. Diffusion 模型再反复回看并改进这条序列。

这样做的好处在于：初始序列可能已经很接近正确答案，但仍有少量局部错误。refinement 给了系统一次新的机会，在保持与谱图一致的前提下，对整条序列做全局改进。

你不需要先学完整的 diffusion 数学推导，才能读懂这个项目。更有用的心智模型是：

- Transformer 是第一阶段生成器
- Diffusion 是第二阶段精修器
- 两者组合后的完整流程，通常比单独使用任意一者更强

相关文件：

- [`instanovo/diffusion/multinomial_diffusion.py`](https://github.com/instadeepai/InstaNovo/blob/main/instanovo/diffusion/multinomial_diffusion.py)
- [`instanovo/diffusion/predict.py`](https://github.com/instadeepai/InstaNovo/blob/main/instanovo/diffusion/predict.py)
- [`instanovo/inference/diffusion.py`](https://github.com/instadeepai/InstaNovo/blob/main/instanovo/inference/diffusion.py)

### 置信度、校准和 FDR

模型最终会输出分数，常见形式是对数概率。一般来说，分数越高越好，但只有当分数和正确性之间关系稳定时，这个分数才真正有用。

这里有两个实践上非常重要的概念：

- **校准（calibration）**：分数更高，是否真的意味着预测更可信？
- **FDR 控制**：如果只保留高于某个阈值的结果，最终会保留多少错误预测？

你不需要先掌握完整的统计校准理论，但至少要理解为什么项目会重视置信度排序、阈值过滤，以及在给定 FDR 下的 recall。

## 第四部分：阅读这个仓库时有帮助的工程知识

### 这里直接会用到的 PyTorch 概念

项目默认你对这些概念不陌生：

- `nn.Module`
- `Dataset` 和 `DataLoader`
- 训练循环
- checkpoint
- tensor shape 和 padding

如果这些概念还不稳，建议在修改模型代码前先补一下。Transformer 和 Diffusion 两条路径里都会频繁出现它们。

### Hugging Face `datasets`

InstaNovo 使用 Hugging Face `datasets` 作为处理后谱图数据的中间表示。这让项目能够用统一的方式，把逐行预处理、过滤、批处理逻辑串进训练和推理流程。

相关代码：

- [`instanovo/common/dataset.py`](https://github.com/instadeepai/InstaNovo/blob/main/instanovo/common/dataset.py)
- [`instanovo/common/predictor.py`](https://github.com/instadeepai/InstaNovo/blob/main/instanovo/common/predictor.py)

### `SpectrumDataFrame`

这是整个项目里最值得优先理解的自定义抽象之一。

`SpectrumDataFrame` 提供了一套统一接口，用来加载和操作多种来源的质谱数据，包括：

- `.mgf`
- `.mzML`
- `.mzXML`
- `.csv`
- `.parquet`
- 内存中的 Pandas / Polars 数据

这很重要，因为真实质谱数据通常规模大、来源杂、预处理麻烦。`SpectrumDataFrame` 把这部分复杂度尽量收敛起来，并且提供了这些能力：

- glob 扩展
- 懒加载
- shuffle
- 转换为 dataset 或表格格式
- 导出为项目原生的 parquet 存储形式

如果你想弄明白“谱图是怎么变成模型输入的”，这里是最好的起点：

- [Explanation: The SpectrumDataFrame](../explanation/spectrum_data_frame.md)
- [`instanovo/utils/data_handler.py`](https://github.com/instadeepai/InstaNovo/blob/main/instanovo/utils/data_handler.py)
- [How-to: Use Your Own Datasets](../how-to/using_custom_datasets.md)

### Hydra 和 OmegaConf

这个项目的训练和推理是强配置驱动的。实践上，这意味着：

- 常见设置放在 YAML 配置里
- CLI 只暴露最常用的一部分参数
- 更细粒度的行为通常通过配置覆盖实现

如果你刚接触 Hydra 风格项目，最重要的理解是：命令行往往不是把所有参数都平铺传进去，而是在选择或覆盖一棵结构化配置树中的值。

适合查看的地方：

- [`instanovo/configs`](https://github.com/instadeepai/InstaNovo/tree/main/instanovo/configs)
- [`instanovo/utils/cli_utils.py`](https://github.com/instadeepai/InstaNovo/blob/main/instanovo/utils/cli_utils.py)
- [Reference: Command-Line Interface](../reference/cli.md)

### `accelerate`

项目的 predictor 和 trainer 基础设施使用了 Hugging Face `accelerate` 来管理设备、分布式执行，以及一部分数据加载细节。

你不需要先掌握 `accelerate` 的全部细节，但最好知道它存在的原因：

- 模型和设备初始化需要在 CPU、GPU、分布式环境下都尽量统一
- 推理和训练循环不应该重复写大量设备管理代码

理解这层抽象的最好入口是：

- [`instanovo/common/predictor.py`](https://github.com/instadeepai/InstaNovo/blob/main/instanovo/common/predictor.py)

## 第五部分：这些概念如何映射到 InstaNovo 项目里

### 顶层命令结构

命令行入口在 [`instanovo/cli.py`](https://github.com/instadeepai/InstaNovo/blob/main/instanovo/cli.py)。它把系统暴露成三种主要使用方式：

- `instanovo predict`：运行完整预测链路
- `instanovo transformer ...`：只使用基础 Transformer 模型
- `instanovo diffusion ...`：只使用 Diffusion 模型

这其实已经把架构表达得很清楚了：

- 一个可独立使用的基础模型
- 一个可独立使用的 refinement 模型
- 一个把两者串起来的完整预测流程

### `instanovo predict` 实际发生了什么

从高层看，组合预测流程大致做了这些事：

1. 解析 CLI 参数并组装配置。
2. 加载 Transformer 模型。
3. 通过 `SpectrumDataFrame` 加载谱图和前体元数据。
4. 用数据处理器把每一行转成模型需要的 tensor。
5. 用 Transformer 解码初始序列。
6. 如果开启 refinement，再把预测结果送给 Diffusion 模型做精修。
7. 计算指标并写出预测表格。

关键实现分散在这些文件里：

- [`instanovo/cli.py`](https://github.com/instadeepai/InstaNovo/blob/main/instanovo/cli.py)
- [`instanovo/common/predictor.py`](https://github.com/instadeepai/InstaNovo/blob/main/instanovo/common/predictor.py)
- [`instanovo/transformer/predict.py`](https://github.com/instadeepai/InstaNovo/blob/main/instanovo/transformer/predict.py)
- [`instanovo/diffusion/predict.py`](https://github.com/instadeepai/InstaNovo/blob/main/instanovo/diffusion/predict.py)

### 数据是怎么进入系统的

预测代码会先加载一个 `SpectrumDataFrame`，把它转换成 Hugging Face dataset，然后再交给任务特定的 `DataProcessor`。

很多领域假设就是在数据处理器这一层进入代码的，例如：

- 哪些列是必需的
- 要保留多少个峰
- 峰如何过滤或归一化
- 前体特征如何打包
- 在有标签时，目标肽段如何 tokenize

读代码时，把职责分成这三层会很有帮助：

- `SpectrumDataFrame`：谱图数据的读取和表示
- `DataProcessor`：模型特定的特征准备
- predictor：整体编排、批处理、解码、输出写入

### 为什么 Transformer 和 Diffusion 各有自己的数据处理器

Transformer 和 Diffusion 并不消费完全相同的输入。

Transformer 路径处理的是第一阶段序列生成所需的输入：

- [`instanovo/transformer/data.py`](https://github.com/instadeepai/InstaNovo/blob/main/instanovo/transformer/data.py)

而 Diffusion 路径在 refinement 模式下，还需要携带待精修的初始序列：

- [`instanovo/diffusion/data.py`](https://github.com/instadeepai/InstaNovo/blob/main/instanovo/diffusion/data.py)
- [`instanovo/diffusion/predict.py`](https://github.com/instadeepai/InstaNovo/blob/main/instanovo/diffusion/predict.py)

这也解释了为什么两个模型共处一个仓库，但仍然拥有各自相对独立的流水线。

### 如何理解输出 CSV

输出表格不只是一个方便查看的结果文件，它也是理解整个系统最直观的抓手之一。

常见列大致表达这些内容：

- 谱图身份信息
- 前体元数据
- 最终预测结果
- 基础模型预测结果
- Diffusion 精修结果
- beam 候选
- 序列置信度
- 在评估模式下的目标序列

如果你在 onboarding 阶段，建议认真读一遍：

- [Prediction Output](../reference/prediction_output.md)

它能帮你把所有抽象层最终落到一个很具体的产物上。

## 第六部分：想修改不同部分代码时，前置知识分别是什么

### 如果你只是想用 InstaNovo

你主要需要：

- 基本的蛋白组学术语
- 对谱图和前体元数据的最小理解
- 知道 `_de novo_` 模式和 evaluation 模式的区别
- 会用 CLI 和配置覆盖

建议从这里开始：

- [Quick overview](./getting_started.md)
- [How-to: Make Predictions with InstaNovo](../how-to/predicting.md)

### 如果你想准备自己的数据集

你需要理解：

- 谱图数据需要哪些列
- annotated 和 unannotated 数据有什么区别
- `SpectrumDataFrame` 如何加载和存储样本
- 什么时候值得转成 parquet 原生格式

建议从这里开始：

- [How-to: Use Your Own Datasets](../how-to/using_custom_datasets.md)
- [Explanation: The SpectrumDataFrame](../explanation/spectrum_data_frame.md)

### 如果你想修改推理行为

你需要理解：

- decoder 接口
- greedy 和 beam search 的区别
- 质量约束和 precursor filtering
- 序列分数如何传播到最终输出

建议从这里开始：

- [`instanovo/inference/interfaces.py`](https://github.com/instadeepai/InstaNovo/blob/main/instanovo/inference/interfaces.py)
- [`instanovo/transformer/predict.py`](https://github.com/instadeepai/InstaNovo/blob/main/instanovo/transformer/predict.py)
- [`instanovo/inference`](https://github.com/instadeepai/InstaNovo/tree/main/instanovo/inference)

### 如果你想修改模型训练

你需要理解：

- PyTorch 训练循环
- `instanovo/configs` 下的配置树
- dataset 是如何创建和批处理的
- trainer 抽象如何被不同模型族共享

建议从这里开始：

- [`instanovo/common/trainer.py`](https://github.com/instadeepai/InstaNovo/blob/main/instanovo/common/trainer.py)
- [`instanovo/transformer/train.py`](https://github.com/instadeepai/InstaNovo/blob/main/instanovo/transformer/train.py)
- [`instanovo/diffusion/train.py`](https://github.com/instadeepai/InstaNovo/blob/main/instanovo/diffusion/train.py)
- [How-to: Train InstaNovo Models](../how-to/training.md)

## 第七部分：一条实用的学习路径

你不需要按最学术的顺序把所有东西一次学完。下面这条路径会把最必要的前置知识放在前面，剩下的可以在实践里逐步补。

### 进入仓库前最好先会的内容

这些知识会立刻产生回报：

- 基本的肽段和 MS/MS 术语
- `m/z`、电荷和前体质量的区别
- `_de novo_` 肽段测序在做什么
- PyTorch 的 `Dataset`、`DataLoader` 和 `nn.Module`
- Transformer 解码的基本直觉

### 可以边用项目边学的内容

这些东西完全可以在使用过程中渐进掌握：

- Diffusion refinement 的细节
- 校准和 FDR 分析
- 残基 remapping 和修饰约定
- 每一份配置文件的内部结构
- `accelerate` 的分布式细节

### 仓库内推荐阅读顺序

如果你想从“用户视角理解”逐步走到“代码视角理解”，推荐顺序如下：

1. [Quick overview](./getting_started.md)
2. [How-to: Make Predictions with InstaNovo](../how-to/predicting.md)
3. [Prediction Output](../reference/prediction_output.md)
4. [Explanation: The SpectrumDataFrame](../explanation/spectrum_data_frame.md)
5. [`instanovo/cli.py`](https://github.com/instadeepai/InstaNovo/blob/main/instanovo/cli.py)
6. [`instanovo/common/predictor.py`](https://github.com/instadeepai/InstaNovo/blob/main/instanovo/common/predictor.py)
7. [`instanovo/transformer/predict.py`](https://github.com/instadeepai/InstaNovo/blob/main/instanovo/transformer/predict.py)
8. [`instanovo/diffusion/predict.py`](https://github.com/instadeepai/InstaNovo/blob/main/instanovo/diffusion/predict.py)
9. [`instanovo/inference`](https://github.com/instadeepai/InstaNovo/tree/main/instanovo/inference)

### 常见卡点

很多初次阅读这个仓库的人，往往会卡在这些地方：

- 把前体信息和碎片峰混为一谈
- 以为这个任务只是普通的序列生成，没有物理约束
- 把 log probability 直接等同于完美校准后的置信度
- 只盯着模型本身，而忽略了解码器在系统里的作用
- 在没建立高层流程图之前，就直接钻进配置细节

如果你发现自己卡在这些点上，建议先回到这篇教程前面的部分，再继续深入实现。

## 第八部分：接下来读什么

当你对这篇教程已经比较熟悉后，下一步该读什么，取决于你想完成什么任务：

- 想把项目完整跑起来：[Quick overview](./getting_started.md)
- 想更细地理解输入输出：[Prediction Output](../reference/prediction_output.md)
- 想准备自己的数据：[How-to: Use Your Own Datasets](../how-to/using_custom_datasets.md)
- 想训练模型：[How-to: Train InstaNovo Models](../how-to/training.md)
- 想理解性能说明：[Explanation: InstaNovo Performance](../explanation/performance.md)

如果你想继续走更偏理论的路线，接下来值得重点补的是：

- 串联质谱中的碎裂模式
- 受约束的序列解码
- 面向离散序列的多项式 diffusion
- `_de novo_` 测序中的校准与 FDR 控制
