# Encoder-DNN: Transformer-Based Prediction of Pollutant–Oxidant Reaction Rate Constants

## 1. Research Overview

### Background and Motivation

Chemical oxidation processes are widely used for the treatment of emerging contaminants in aquatic environments. The reaction kinetics between pollutants and reactive oxidants are fundamental to understanding contaminant transformation, evaluating oxidation efficiency, and assessing the applicability of different oxidation systems.

The second-order reaction rate constant (\(k\)) is a key kinetic parameter governing the reaction between a pollutant and an oxidant. However, experimentally determined rate constants are available for only a limited number of pollutant–oxidant combinations. Experimental measurements across different compounds and oxidation systems are also time-consuming, making it difficult to obtain comprehensive kinetic information for the rapidly expanding range of emerging contaminants.

Machine learning provides an alternative approach to estimating reaction rate constants from molecular structures and reaction conditions. However, accurate prediction requires representations that capture not only molecular structural characteristics but also oxidant identity and the influence of reaction conditions.

### Research Objective

This project develops a Transformer encoder–DNN framework for predicting second-order reaction rate constants (\(\log k\)) of pollutant–oxidant reactions in aqueous oxidation systems.

The central objective is to establish a structure- and reaction-condition-aware predictive model that learns the nonlinear relationships between pollutant molecular structures, oxidant identities, reaction conditions, and reaction kinetics.

Given a tokenized molecular representation of a pollutant–oxidant reaction and its corresponding reaction conditions, the model predicts the logarithm of the second-order reaction rate constant.

The prediction task can be expressed as:

\[
\widehat{\log k}=f_{\theta}(S_{\mathrm{pollutant}},S_{\mathrm{oxidant}},\mathrm{pH})
\]

where \(S_{\mathrm{pollutant}}\) and \(S_{\mathrm{oxidant}}\) represent the molecular inputs of the pollutant and oxidant, respectively, and \(f_{\theta}\) denotes the proposed Transformer encoder–DNN model.

The current implementation incorporates pH as a numerical reaction-condition feature.

## 2. Model Architecture and Methodology

The proposed framework combines a pretrained Transformer encoder with a deep neural network (DNN) regression head. It integrates molecular sequence representation learning, reaction-condition incorporation, and nonlinear regression into a unified prediction workflow.

### 2.1 Molecular Sequence Representation

Pollutant and oxidant molecular structures are represented as tokenized molecular sequences and provided to the Transformer encoder.

The encoder captures contextual relationships among molecular tokens and generates contextualized molecular representations. A pretrained molecular Transformer can be fine-tuned for the reaction-rate prediction task, allowing the model to leverage previously learned molecular representations.

### 2.2 Molecular Representation Aggregation

The contextualized token representations are aggregated into a fixed-dimensional molecular representation for downstream regression.

Three aggregation strategies are supported:

- **Mean pooling:** averages the contextualized token representations.
- **CLS pooling:** uses the representation of the designated classification token.
- **Attention pooling:** applies a learnable attention mechanism to aggregate token-level information.

These strategies provide alternative approaches to converting variable-length molecular sequences into fixed-dimensional representations.

### 2.3 Reaction-Condition Incorporation

Reaction conditions are incorporated into the prediction framework to account for their influence on reaction kinetics.

The current implementation supports pH conditioning through the following strategies:

- **Feature concatenation:** concatenates the numerical pH representation with the aggregated molecular representation.
- **FiLM conditioning:** uses pH-dependent feature-wise linear modulation to adjust the molecular representation.
- **pH-aware attention pooling:** incorporates pH information into the attention-based representation aggregation process.

These strategies allow the model to account for reaction-condition-dependent changes in the relationship between molecular structure and reaction kinetics.

### 2.4 DNN Regression

The aggregated molecular representation, together with the selected reaction-condition features, is passed to a DNN regression head.

The DNN learns nonlinear mappings between molecular representations, reaction conditions, and experimental reaction-rate constants.

The model produces a continuous prediction of \(\log k\), which can subsequently be evaluated against experimentally determined values.

### 2.5 Training and Model Selection

The model is optimized using supervised regression on the training dataset, with a separate validation dataset used for performance monitoring and checkpoint selection.

The checkpoint with the lowest validation RMSE is selected as the final model:

\[
\theta^*=\arg\min_{\theta}\mathrm{RMSE}_{\mathrm{validation}}(\theta)
\]

The independent test set is used exclusively for final performance evaluation. Test-set RMSE is never used for checkpoint selection, preventing information leakage from the independent test data.

## 3. Methodological Characteristics

The main characteristics of this implementation include:

1. **Transformer-based molecular representation learning:** uses contextualized molecular sequence representations to capture structural information relevant to reaction kinetics.
2. **Oxidant-aware prediction:** incorporates pollutant and oxidant molecular inputs to learn reaction-specific kinetic relationships.
3. **Reaction-condition-aware modeling:** integrates pH through alternative conditioning and representation aggregation strategies.
4. **Pretrained encoder fine-tuning:** supports loading pretrained molecular Transformer parameters and adapting them to reaction-rate prediction.
5. **Independent test evaluation:** selects model parameters exclusively using validation RMSE and evaluates generalization on an independent test set.

The repository focuses specifically on reaction-rate constant prediction. It does not implement transformation-product generation, reaction pathway prediction, or experimental data curation.

## 4. Repository Structure

```text
.
├── aop/
│   ├── ...
├── batch_training_Ultra_light.ipynb
├── batch_training_Ultra_light.py
├── training_light.py
├── Build_Pytorch_model.py
├── preprocess_ultralight.py
├── requirements-logk.txt
└── tests/
    └── ...
```

Main components:

- `batch_training_Ultra_light.ipynb`: main notebook entry point for configuring paths, preprocessing datasets, training models, selecting checkpoints, and evaluating independent test data.
- `batch_training_Ultra_light.py`: model configuration, preprocessing orchestration, training and evaluation workflows, and prediction result export.
- `training_light.py`: Transformer encoder, representation pooling, pH conditioning, pretrained checkpoint loading, and optimizer construction.
- `Build_Pytorch_model.py`: DNN regression head, encoder freezing, layer-wise learning rate decay (LLRD), regression metrics, and training/evaluation loops.
- `preprocess_ultralight.py`: preprocessing of tokenized molecular sequences and numerical targets into serialized tensor datasets.
- `aop/`: task-specific data fields, dataset handling, embedding utilities, argument parsing, and supporting functions.
- `tests/`: isolated tests for DNN operations and training utilities.

All active source imports use the `aop` package.

## 5. Input Data Preparation

The current implementation expects six UTF-8 text files containing the source sequences and target values for the training, validation, and test splits.

The required files are:

```text
src-train.txt
src-val.txt
src-test.txt

tgt-train.txt
tgt-val.txt
tgt-test.txt
```

All six files should be placed in the directory specified by `DATA_DIR` in the notebook.

### Source Files

Each line in a source file represents one tokenized pollutant–oxidant molecular input.

The source sequences must be tokenized before being passed to the preprocessing pipeline.

### Target Files

Each line in a target file contains the numerical regression label followed by the corresponding numerical reaction conditions, separated by spaces.

For example:

```text
-3.42 7.00
```

Here:

- `-3.42` represents the experimental \(\log k\) value.
- `7.00` represents the corresponding pH value.

The first target token is interpreted as the regression label. Subsequent tokens represent numerical reaction conditions. The current implementation uses pH.

Source and target files must have matching line counts and consistent sample ordering within each split.

### Preprocessing

The preprocessing pipeline converts tokenized sequences and numerical targets into serialized PyTorch datasets.

The generated files use the following naming convention:

```text
aop.train.0.pt
aop.valid.0.pt
aop.test.0.pt
aop.vocab.pt
```

The output prefix is configured under `DATA_DIR`.

The current preprocessing workflow expects each dataset split to fit within a single shard. The `shard_size` parameter can be increased when necessary.

## 6. Installation and Environment

### Software Requirements

The dependencies are pinned to maintain compatibility with the legacy Transformer and text-processing implementation.

Recommended environment:

| Component | Version |
|---|---|
| Python | 3.8 |
| PyTorch | 1.8.2 |
| torchtext | 0.9.1 |
| CUDA | 11.1 (GPU installation) |

Python 3.8 or earlier is required for the specified legacy PyTorch environment.

The implementation uses the legacy torchtext API through `torchtext.legacy`, retaining the `Field`, `Dataset`, and `Iterator` interfaces. Compatibility aliases are also provided for older serialized objects referencing previous torchtext module paths.

### GPU Installation

For CUDA 11.1 on Linux or Windows:

```bash
pip install torch==1.8.2+cu111 -f https://download.pytorch.org/whl/lts/1.8/torch_lts.html

pip install -r requirements-logk.txt
```

### CPU Installation

For CPU-only environments:

```bash
pip install torch==1.8.2+cpu -f https://download.pytorch.org/whl/lts/1.8/torch_lts.html

pip install -r requirements-logk.txt
```

Install PyTorch before installing the remaining dependencies.

## 7. Running the Model

The complete workflow is organized around the main notebook:

`batch_training_Ultra_light.ipynb`

### Step 1. Configure Data and Output Directories

Set the input and output directories in the notebook configuration cell:

```python
DATA_DIR = ""
OUTPUT_DIR = ""
```

### Step 2. Configure the Pretrained Encoder

To fine-tune a pretrained molecular Transformer, specify:

```python
PRETRAINED_ENCODER_CHECKPOINT = ""
```

Set the following option to `False` if the encoder is to be initialized from scratch:

```python
USE_PRETRAINED_ENCODER = False
```

If the vocabulary and fields object is stored separately from the model checkpoint, configure:

```python
PRETRAINED_VOCAB = ""
```

### Step 3. Preprocess the Datasets

Execute the preprocessing workflow to generate the serialized training, validation, and test datasets.

Ensure that the six input files are correctly configured and that source and target samples are aligned.

### Step 4. Configure and Train the Model

Configure the model architecture, pooling strategy, pH conditioning method, optimizer, and training hyperparameters.

Run the training workflow using the prepared training and validation datasets.

### Step 5. Select the Best Checkpoint

The model checkpoint is selected according to the lowest validation RMSE recorded in `log.csv`.

The selection criterion is fixed to validation RMSE. No test-set metric is involved in checkpoint selection.

### Step 6. Evaluate the Independent Test Set

After selecting the best validation checkpoint, execute the test workflow to obtain independent test predictions and calculate the corresponding performance metrics.

The same validation-selected checkpoint is used for validation prediction export and independent test evaluation.

## 8. Prediction Outputs and Evaluation

The prediction workflow exports regression results and evaluation metrics without saving intermediate molecular representations.

Sample-level outputs include:

- `sample_id`: sample identifier.
- `src`: input molecular sequence.
- `tokens`: tokenized input.
- `label`: experimental \(\log k\).
- `prediction`: predicted \(\log k\).
- `error`: prediction error.
- `ros`: oxidant system identifier.

Performance metrics include RMSE, R², and other implemented regression evaluation statistics.

No embedding vectors, encoder embeddings, attention weights, or attention maps are exported or saved.

## 9. Model Scope and Limitations

This repository implements a Transformer encoder–DNN regression framework for pollutant–oxidant reaction-rate prediction.

The current implementation supports:

- Transformer-based molecular sequence encoding.
- Mean, CLS, and attention-based representation pooling.
- Numerical pH incorporation.
- FiLM and feature-concatenation conditioning.
- Pretrained encoder loading and fine-tuning.
- Encoder freezing and layer-wise learning rate decay.
- Validation-based checkpoint selection.
- Independent test-set evaluation.

The following tasks are outside the scope of this repository:

- Raw experimental data extraction and literature-based kinetic data curation.
- SMILES generation and molecular tokenization.
- Compound-disjoint dataset partitioning.
- Transformation-product prediction and reaction pathway generation.
- Mechanistic reaction-rate estimation.

These procedures should be performed separately before using the prediction framework.

## 10. Validation and Reproducibility

The repository includes isolated tests for DNN forward and backward propagation, regression metrics, and training utilities.

A complete preprocessing–training–testing workflow requires:

1. A compatible Python and dependency environment.
2. The six prepared source and target text files.
3. A compatible pretrained molecular Transformer checkpoint, if pretrained initialization is enabled.
4. Appropriate GPU or CPU resources.

The uploaded repository does not include the complete experimental datasets or pretrained model checkpoints. Therefore, the included smoke tests do not establish end-to-end reproducibility of the reported reaction-rate prediction performance.

For reproducible evaluation, the training, validation, and independent test partitions must be kept consistent with the corresponding experimental study.