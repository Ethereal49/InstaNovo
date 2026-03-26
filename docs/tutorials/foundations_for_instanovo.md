# Tutorial: Foundations for Understanding InstaNovo

This tutorial is for readers who are comfortable with Python and have seen common deep learning ideas before, but are new to proteomics, tandem mass spectrometry, or _de novo_ peptide sequencing.

The goal is not to turn you into a proteomics specialist in one sitting. The goal is to give you enough domain and engineering context to understand what InstaNovo is solving, how the project is structured, and where to go next when you want to read code, run experiments, or train your own models.

By the end of this guide, you should be able to answer the following questions:

- What is the prediction problem that InstaNovo solves?
- What information is present in an MS/MS spectrum?
- Why is _de novo_ sequencing difficult?
- Why does the project use both a transformer model and a diffusion model?
- How do the main concepts in the domain map onto the codebase?

## Part 1: Domain background

### Proteins, peptides, and amino acids

Proteins are long biological molecules made up of amino acids. In many proteomics workflows, proteins are digested into shorter pieces called **peptides**, and the peptides are measured with a mass spectrometer.

For InstaNovo, the central object is usually a peptide sequence such as:

```text
PEPTIDE
```

This is the sequence we want the model to recover from a measured spectrum.

Three practical domain ideas are enough to get started:

- A peptide is an ordered sequence of amino acids.
- Each amino acid has a characteristic mass.
- The total mass of the peptide strongly constrains which sequences are plausible.

That last point matters throughout the codebase. Many parts of the project rely on mass consistency, not just language-model-style next-token prediction.

### What a mass spectrometer measures

In tandem mass spectrometry (MS/MS), a peptide is first selected as a **precursor ion** and then fragmented into smaller ions. The instrument records peaks, where each peak has:

- an `m/z` value: mass-to-charge ratio
- an intensity: how strong the measured signal is

The result is a spectrum: a set of fragment peaks that indirectly encode the peptide sequence.

In practice, the model also needs precursor-level information:

- the precursor `m/z`
- the precursor charge
- the implied precursor mass

These values appear throughout InstaNovo's input pipeline and prediction output.

### Why fragmentation helps sequence a peptide

When a peptide breaks at different positions, it produces fragment ions whose masses correspond to prefixes or suffixes of the sequence. If the spectrum were perfect and complete, you could in principle reconstruct the sequence by matching mass differences between peaks to amino-acid masses.

Real spectra are not perfect:

- some expected peaks are missing
- some peaks are noisy or unrelated
- multiple amino-acid combinations can produce similar masses
- modifications change residue masses
- isoleucine and leucine are isobaric in standard MS/MS settings

That is why the task is hard enough to need statistical models and search algorithms.

### `m/z`, charge, and precursor mass

If you are new to mass spectrometry, this is the smallest useful mental model:

- **Mass** is what we care about chemically.
- **Charge** is how many charges an ion carries.
- **`m/z`** is what the instrument reports.

Two peptides with different charges can appear at different `m/z` values even if they are related by mass. This is why the input pipeline does not treat a spectrum as just a list of peaks. It also carries precursor metadata into the model and the decoders.

### Post-translational modifications

Peptides are not always composed only of the canonical amino acids. They may contain **post-translational modifications (PTMs)** such as oxidation or phosphorylation. A modification changes the residue mass and therefore changes which sequences are consistent with the measured spectrum.

At a practical level, you do not need deep PTM expertise before using InstaNovo, but you do need to know:

- modifications alter sequence masses
- residue vocabularies may include modified residues
- different datasets may encode modifications differently

The project surfaces this through residue handling and modification reference material:

- [Supported Modifications](../reference/modifications.md)
- [`instanovo/utils/residues.py`](https://github.com/instadeepai/InstaNovo/blob/main/instanovo/utils/residues.py)

## Part 2: What _de novo_ peptide sequencing is solving

### Database search versus _de novo_ sequencing

In classical database search, you identify peptides by matching spectra against a known protein database. This works well when the peptide likely exists in the database and the search space is well defined.

_De novo_ peptide sequencing asks a harder question:

> Given only the spectrum and precursor information, what peptide sequence most likely produced it?

This is useful when:

- the sequence may not be in a reference database
- the sample is novel or poorly annotated
- you want to recover unexpected peptides, variants, or unusual fragments

InstaNovo is designed for that setting.

### Why _de novo_ sequencing is difficult

There are several sources of ambiguity:

- spectra are incomplete and noisy
- multiple sequences can explain similar evidence
- precursor mass narrows the search space but does not uniquely identify the sequence
- some residues are hard to distinguish from fragment evidence alone
- modifications make the vocabulary and mass accounting more complex

So the task is not only "predict the next amino acid". It is also "search efficiently through sequences that are chemically plausible and globally consistent with the spectrum."

That is why InstaNovo combines learned models with explicit decoding logic.

### What counts as input and output

At a high level, InstaNovo consumes:

- a spectrum: fragment `m/z` values and intensities
- precursor metadata: mass, charge, `m/z`
- optionally a target sequence, if you are evaluating or training

And it produces:

- a predicted peptide sequence
- a sequence-level confidence or log probability
- optional token-level log probabilities
- optional beam candidates
- precursor-consistency information and evaluation metrics

You can see this shape reflected in the predictor and metrics code:

- [`instanovo/common/predictor.py`](https://github.com/instadeepai/InstaNovo/blob/main/instanovo/common/predictor.py)
- [`instanovo/utils/metrics.py`](https://github.com/instadeepai/InstaNovo/blob/main/instanovo/utils/metrics.py)
- [Prediction Output](../reference/prediction_output.md)

### Why evaluation is more nuanced than exact match

Peptide sequencing is often reported with several complementary views:

- **Peptide-level accuracy**: was the full sequence exactly correct?
- **Amino-acid precision/recall**: how much of the sequence was locally correct?
- **Precursor match**: does the predicted sequence mass agree with the measured precursor mass?
- **Confidence filtering / FDR control**: how much correct signal remains if we keep only high-confidence predictions?

This matters because not all mistakes are equal. A nearly correct peptide is different from a chemically impossible one, and a model that ranks correct sequences above incorrect ones is more useful than one that emits poorly calibrated confidence.

InstaNovo's metric utilities explicitly support these ideas, including peptide and amino-acid precision/recall, precursor matching, and FDR-style analysis:

- [`instanovo/utils/metrics.py`](https://github.com/instadeepai/InstaNovo/blob/main/instanovo/utils/metrics.py)
- [Explanation: InstaNovo Performance](../explanation/performance.md)
- [Winnow: calibrated confidence and FDR control for de novo sequencing](../blog/calibrated-confidence-and-fdr-control-for-de-novo-sequencing.md)

## Part 3: The machine learning ideas you need

You do not need every detail of modern generative modeling to read this repo effectively. You do need a practical understanding of the following pieces.

### Sequence generation with a transformer

The base InstaNovo model is a transformer-based sequence model. Intuitively, it learns to map a representation of the spectrum to a peptide sequence one token at a time.

When reading the project, treat the transformer as the system that answers:

> "Given this spectrum and the partial sequence generated so far, which amino acid token is most plausible next?"

This is why sequence decoding matters: the model gives scores for candidate continuations, and a decoder turns those local scores into full sequences.

Relevant files:

- [`instanovo/transformer/model.py`](https://github.com/instadeepai/InstaNovo/blob/main/instanovo/transformer/model.py)
- [`instanovo/transformer/predict.py`](https://github.com/instadeepai/InstaNovo/blob/main/instanovo/transformer/predict.py)
- [`instanovo/inference/interfaces.py`](https://github.com/instadeepai/InstaNovo/blob/main/instanovo/inference/interfaces.py)

### Greedy search, beam search, and knapsack beam search

After the model scores candidate next tokens, the project still needs a strategy for constructing full sequences.

The common decoding strategies in this repo are:

- **Greedy search**: always pick the best local choice
- **Beam search**: keep several strong partial candidates at each step
- **Knapsack beam search**: add mass-based constraints so the search remains chemically plausible

This is an important conceptual point. InstaNovo is not only a neural network; it is a neural network plus a structured search procedure.

In code, this lives in:

- [`instanovo/inference/greedy_search.py`](https://github.com/instadeepai/InstaNovo/blob/main/instanovo/inference/greedy_search.py)
- [`instanovo/inference/beam_search.py`](https://github.com/instadeepai/InstaNovo/blob/main/instanovo/inference/beam_search.py)
- [`instanovo/inference/knapsack_beam_search.py`](https://github.com/instadeepai/InstaNovo/blob/main/instanovo/inference/knapsack_beam_search.py)
- [`instanovo/transformer/predict.py`](https://github.com/instadeepai/InstaNovo/blob/main/instanovo/transformer/predict.py)

If you are comfortable with language-model decoding, the new idea here is that peptide sequencing has much stronger physical constraints than ordinary text generation.

### Why the project also uses a diffusion model

InstaNovo+ is a multinomial diffusion model used to refine sequences. The practical way to think about it is:

1. The transformer proposes a strong initial candidate.
2. The diffusion model revisits and improves that candidate through iterative refinement.

This is useful because the initial sequence may be close to correct but still contain a few local errors. Refinement gives the system another chance to improve the global sequence while staying grounded in the spectrum.

You do not need the full mathematics of diffusion models to read the repo productively. The useful mental model is:

- the transformer is the first-pass generator
- the diffusion model is the sequence refiner
- the combined pipeline often performs better than either stage alone

Relevant files:

- [`instanovo/diffusion/multinomial_diffusion.py`](https://github.com/instadeepai/InstaNovo/blob/main/instanovo/diffusion/multinomial_diffusion.py)
- [`instanovo/diffusion/predict.py`](https://github.com/instadeepai/InstaNovo/blob/main/instanovo/diffusion/predict.py)
- [`instanovo/inference/diffusion.py`](https://github.com/instadeepai/InstaNovo/blob/main/instanovo/inference/diffusion.py)

### Confidence, calibration, and FDR

The model outputs scores, usually in the form of log probabilities. Higher scores are generally better, but a score is only truly useful if it correlates well with correctness.

Two practical ideas matter here:

- **Calibration**: does a higher score really mean a more trustworthy prediction?
- **FDR control**: if you keep only predictions above a threshold, what fraction are expected to be wrong?

You do not need to master statistical calibration theory before using InstaNovo. What matters is understanding why the project cares about confidence ranking, thresholding, and recall at a target FDR.

## Part 4: Engineering knowledge that helps you read the repo

### PyTorch concepts that show up directly

The project assumes comfort with:

- `nn.Module`
- `Dataset` and `DataLoader`
- training loops
- checkpoints
- tensor shapes and padding

If any of these are still shaky, it is worth reviewing them before modifying model code. They show up in both the transformer and diffusion paths.

### Hugging Face `datasets`

InstaNovo uses Hugging Face `datasets` as an intermediate representation for processed spectral data. This gives the project a consistent way to map row-wise preprocessing, filtering, and batching logic into training and inference pipelines.

See:

- [`instanovo/common/dataset.py`](https://github.com/instadeepai/InstaNovo/blob/main/instanovo/common/dataset.py)
- [`instanovo/common/predictor.py`](https://github.com/instadeepai/InstaNovo/blob/main/instanovo/common/predictor.py)

### `SpectrumDataFrame`

This is one of the most important project-specific abstractions.

`SpectrumDataFrame` provides a unified way to load and manipulate mass spectrometry data from multiple sources:

- `.mgf`
- `.mzML`
- `.mzXML`
- `.csv`
- `.parquet`
- in-memory Pandas or Polars data

This matters because raw mass spectrometry data can be large, heterogeneous, and awkward to preprocess. `SpectrumDataFrame` hides much of that complexity and provides features such as:

- glob expansion
- lazy loading
- shuffling
- conversion to dataset/table formats
- export to native parquet-backed storage

Start here if you want to understand how spectra become model-ready examples:

- [Explanation: The SpectrumDataFrame](../explanation/spectrum_data_frame.md)
- [`instanovo/utils/data_handler.py`](https://github.com/instadeepai/InstaNovo/blob/main/instanovo/utils/data_handler.py)
- [How-to: Use Your Own Datasets](../how-to/using_custom_datasets.md)

### Hydra and OmegaConf

The project uses configuration-driven training and inference. In practice, this means:

- common settings live in YAML config files
- CLI flags cover only the most common arguments
- deeper behavior is often controlled through config overrides

If you are new to Hydra-style projects, the key idea is that the command line usually selects or overrides values in a structured config tree rather than passing every parameter explicitly.

Useful places to inspect:

- [`instanovo/configs`](https://github.com/instadeepai/InstaNovo/tree/main/instanovo/configs)
- [`instanovo/utils/cli_utils.py`](https://github.com/instadeepai/InstaNovo/blob/main/instanovo/utils/cli_utils.py)
- [Reference: Command-Line Interface](../reference/cli.md)

### `accelerate`

The predictor and trainer infrastructure uses Hugging Face `accelerate` to manage devices, distributed execution, and some data-loading concerns.

You do not need to learn every detail of `accelerate` before reading the project, but you should recognize why it exists:

- model/device setup should work across CPUs, GPUs, and distributed runs
- inference and training loops should not duplicate device-management code

The common predictor base class is a good place to see this abstraction:

- [`instanovo/common/predictor.py`](https://github.com/instadeepai/InstaNovo/blob/main/instanovo/common/predictor.py)

## Part 5: How the concepts map onto InstaNovo

### The top-level command structure

The command-line entrypoint is [`instanovo/cli.py`](https://github.com/instadeepai/InstaNovo/blob/main/instanovo/cli.py). It exposes three main ways to think about the system:

- `instanovo predict`: run the combined pipeline
- `instanovo transformer ...`: work only with the base transformer model
- `instanovo diffusion ...`: work only with the diffusion model

This already reflects the architecture:

- a standalone base model
- a standalone refinement model
- a combined prediction path that chains them together

### What happens during `instanovo predict`

At a high level, the combined prediction path does the following:

1. Parse CLI arguments and compose the config.
2. Load the transformer model.
3. Load spectra and precursor metadata through `SpectrumDataFrame`.
4. Convert rows into model-ready tensors with a data processor.
5. Decode candidate sequences from the transformer.
6. Optionally pass predictions into the diffusion model for refinement.
7. Compute metrics and save a prediction table.

The relevant implementation is split across:

- [`instanovo/cli.py`](https://github.com/instadeepai/InstaNovo/blob/main/instanovo/cli.py)
- [`instanovo/common/predictor.py`](https://github.com/instadeepai/InstaNovo/blob/main/instanovo/common/predictor.py)
- [`instanovo/transformer/predict.py`](https://github.com/instadeepai/InstaNovo/blob/main/instanovo/transformer/predict.py)
- [`instanovo/diffusion/predict.py`](https://github.com/instadeepai/InstaNovo/blob/main/instanovo/diffusion/predict.py)

### How the data enters the system

The prediction code first loads a `SpectrumDataFrame`, then converts it to a Hugging Face dataset, then applies a task-specific `DataProcessor`.

That data processor is where many domain assumptions become code:

- which columns are required
- how many peaks to keep
- how peaks are filtered or normalized
- how precursor features are packaged
- how target peptides are tokenized when labels are available

This division of responsibility is useful when reading the code:

- `SpectrumDataFrame`: ingestion and representation of spectra
- `DataProcessor`: model-specific feature preparation
- predictor: orchestration, batching, decoding, and output writing

### Why there are separate transformer and diffusion data processors

The transformer and diffusion models do not consume exactly the same inputs.

The transformer predictor prepares spectra for first-pass sequence generation:

- [`instanovo/transformer/data.py`](https://github.com/instadeepai/InstaNovo/blob/main/instanovo/transformer/data.py)

The diffusion predictor prepares spectra and, when refining, also carries the initial sequence to improve:

- [`instanovo/diffusion/data.py`](https://github.com/instadeepai/InstaNovo/blob/main/instanovo/diffusion/data.py)
- [`instanovo/diffusion/predict.py`](https://github.com/instadeepai/InstaNovo/blob/main/instanovo/diffusion/predict.py)

This separation helps explain why both models live in the same project but still have their own pipelines.

### How to think about the output CSV

The output table is not just a convenience artifact. It is one of the easiest ways to understand the system.

Columns commonly represent:

- spectrum identity
- precursor metadata
- final predictions
- base-model predictions
- diffusion-model predictions
- beam candidates
- sequence confidence values
- target sequences in evaluation mode

If you are onboarding to the repo, spend time reading:

- [Prediction Output](../reference/prediction_output.md)

It will give you a concrete handle on what all the abstraction layers are ultimately producing.

## Part 6: What you should know before editing different parts of the project

### If you want to use InstaNovo

You mostly need:

- basic proteomics vocabulary
- the idea of spectra plus precursor metadata
- the difference between `_de novo_` mode and evaluation mode
- comfort with CLI commands and config overrides

Start with:

- [Quick overview](./getting_started.md)
- [How-to: Make Predictions with InstaNovo](../how-to/predicting.md)

### If you want to prepare custom datasets

You should understand:

- the required spectrum columns
- annotated versus unannotated data
- how `SpectrumDataFrame` loads and stores examples
- when parquet-backed native format is helpful

Start with:

- [How-to: Use Your Own Datasets](../how-to/using_custom_datasets.md)
- [Explanation: The SpectrumDataFrame](../explanation/spectrum_data_frame.md)

### If you want to modify inference behavior

You should understand:

- decoder interfaces
- greedy versus beam search
- mass constraints and precursor filtering
- how sequence scores are propagated into outputs

Start with:

- [`instanovo/inference/interfaces.py`](https://github.com/instadeepai/InstaNovo/blob/main/instanovo/inference/interfaces.py)
- [`instanovo/transformer/predict.py`](https://github.com/instadeepai/InstaNovo/blob/main/instanovo/transformer/predict.py)
- [`instanovo/inference`](https://github.com/instadeepai/InstaNovo/tree/main/instanovo/inference)

### If you want to modify model training

You should understand:

- PyTorch training loops
- the config tree under `instanovo/configs`
- how datasets are created and batched
- how trainer abstractions are shared between model families

Start with:

- [`instanovo/common/trainer.py`](https://github.com/instadeepai/InstaNovo/blob/main/instanovo/common/trainer.py)
- [`instanovo/transformer/train.py`](https://github.com/instadeepai/InstaNovo/blob/main/instanovo/transformer/train.py)
- [`instanovo/diffusion/train.py`](https://github.com/instadeepai/InstaNovo/blob/main/instanovo/diffusion/train.py)
- [How-to: Train InstaNovo Models](../how-to/training.md)

## Part 7: A practical learning path

You do not need to learn everything in order. The path below keeps the minimum prerequisites in front and lets the rest come in context.

### What to learn before diving into the repo

These topics will pay off immediately:

- basic peptide and MS/MS terminology
- how `m/z`, charge, and precursor mass differ
- the idea of _de novo_ peptide sequencing
- PyTorch `Dataset`, `DataLoader`, and `nn.Module`
- transformer decoding at a conceptual level

### What you can safely learn while using the project

These topics can be learned incrementally:

- the details of diffusion refinement
- calibration and FDR analysis
- residue remapping and modification conventions
- the internal shape of every config file
- distributed execution details in `accelerate`

### Recommended reading order inside this repo

If you want a clean progression from user-level understanding to code-level understanding, use this order:

1. [Quick overview](./getting_started.md)
2. [How-to: Make Predictions with InstaNovo](../how-to/predicting.md)
3. [Prediction Output](../reference/prediction_output.md)
4. [Explanation: The SpectrumDataFrame](../explanation/spectrum_data_frame.md)
5. [`instanovo/cli.py`](https://github.com/instadeepai/InstaNovo/blob/main/instanovo/cli.py)
6. [`instanovo/common/predictor.py`](https://github.com/instadeepai/InstaNovo/blob/main/instanovo/common/predictor.py)
7. [`instanovo/transformer/predict.py`](https://github.com/instadeepai/InstaNovo/blob/main/instanovo/transformer/predict.py)
8. [`instanovo/diffusion/predict.py`](https://github.com/instadeepai/InstaNovo/blob/main/instanovo/diffusion/predict.py)
9. [`instanovo/inference`](https://github.com/instadeepai/InstaNovo/tree/main/instanovo/inference)

### Common sticking points

Most new readers get slowed down by one of these:

- confusing precursor information with fragment peaks
- assuming the task is plain sequence generation with no physical constraints
- treating log probability as perfect confidence calibration
- overlooking the role of the decoder and focusing only on the model
- reading config-heavy code without first understanding the high-level pipeline

If any of these are happening, step back to the earlier sections of this tutorial before going deeper into the implementation.

## Part 8: Where to go next

Once this guide feels comfortable, the next best document depends on what you want to do:

- run the project end to end: [Quick overview](./getting_started.md)
- understand inputs and outputs in detail: [Prediction Output](../reference/prediction_output.md)
- prepare your own data: [How-to: Use Your Own Datasets](../how-to/using_custom_datasets.md)
- train models: [How-to: Train InstaNovo Models](../how-to/training.md)
- understand performance claims: [Explanation: InstaNovo Performance](../explanation/performance.md)

If you want a deeper theoretical path after that, focus next on:

- tandem mass spectrometry fragmentation patterns
- constrained sequence decoding
- multinomial diffusion for discrete sequences
- calibration and FDR control for _de novo_ sequencing
