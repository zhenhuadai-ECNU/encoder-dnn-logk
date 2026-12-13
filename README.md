# Encoder-DNN for Pollutant--Oxidant Reaction Rate Prediction

## Overview

This repository implements a Transformer encoder--DNN framework to
predict second-order reaction rate constants (`log k`) for
pollutant--oxidant reactions in aqueous oxidation systems. The model
takes tokenized pollutant and oxidant molecular sequences, together with
numerical reaction conditions, as inputs and learns their relationship
with experimentally measured reaction kinetics.

The framework supports pretrained molecular Transformer fine-tuning,
alternative molecular representation pooling strategies, and pH
conditioning. Model selection is based exclusively on validation RMSE,
followed by independent test-set evaluation. Prediction exports contain
sample-level inputs, labels, predictions, errors, and evaluation
metrics, without saving embedding vectors or attention weights.

## Model Workflow

``` text
Tokenized pollutant–oxidant sequences + numerical targets/conditions
                              |
                              v
                    preprocess_ultralight.py
                              |
                              v
                     Serialized .pt datasets
                              |
                              v
                       LogKBatch iterator
                              |
                              v
                 Pretrained Transformer encoder
                              |
                              v
                  Molecular representation pooling
                              |
                              v
                    Optional pH conditioning
                              |
                              v
                       DNN regression head
                              |
                              v
                  Validation-RMSE checkpoint selection
                              |
                              v
                    Independent test evaluation
```

## Repository Structure

-   `batch_training_Ultra_light.ipynb`: Main notebook for path
    configuration, preprocessing, training, checkpoint selection, and
    test evaluation.
-   `batch_training_Ultra_light.py`: Model configuration, preprocessing
    orchestration, training/evaluation workflow, and result export.
-   `training_light.py`: Transformer encoder, representation pooling, pH
    conditioning, pretrained checkpoint loading, and optimizer
    construction.
-   `Build_Pytorch_model.py`: DNN regression head, encoder freezing,
    layer-wise learning rate decay (LLRD), metrics, and
    training/evaluation loops.
-   `preprocess_ultralight.py`: Preprocessing of tokenized source
    sequences and numerical targets into serialized PyTorch datasets.
-   `aop/`: Task-specific text fields, dataset handling, embeddings,
    argument parsing, and utilities.
-   `tests/`: Tests for DNN operations and training utilities.

All active source imports use the `aop` package. Compatibility aliases
are provided for loading older serialized objects that refer to previous
module paths.

## Input Data

Prepare six UTF-8 text files in the directory configured by `DATA_DIR`
in the notebook:

``` text
src-train.txt
src-val.txt
src-test.txt
tgt-train.txt
tgt-val.txt
tgt-test.txt
```

### Source Files

Each line contains one already-tokenized pollutant--oxidant molecular
input. Source sequences must be tokenized before preprocessing.

### Target Files

Each line contains the numerical `log k` label followed by numerical
reaction conditions, separated by spaces. For example:

``` text
-3.42 7.00
```

The first token is the regression label; subsequent tokens represent
numerical conditions. The current workflow uses pH. Source and target
files must have matching line counts and consistent sample ordering
within each split.

### Preprocessing

The preprocessing script generates serialized datasets using the prefix
`<DATA_DIR>/aop`:

``` text
aop.train.0.pt
aop.valid.0.pt
aop.test.0.pt
aop.vocab.pt
```

The current workflow expects each split to fit in one shard. Increase
`shard_size` if necessary.

## Environment

The dependency pins target the legacy PyTorch 1.8 release line and
Python 3.6--3.8; Python 3.8 is recommended.

  Component   Version
  ----------- -------------------------
  Python      3.8 or earlier
  PyTorch     1.8.2
  torchtext   0.9.1
  CUDA        11.1 (GPU installation)

The implementation uses the legacy torchtext API through
`torchtext.legacy`, retaining the `Field`, `Dataset`, and `Iterator`
interfaces. Compatibility aliases are included for older serialized
objects that refer to previous torchtext module paths.

### GPU Installation

For CUDA 11.1 on Linux or Windows:

``` bash
pip install torch==1.8.2+cu111 -f https://download.pytorch.org/whl/lts/1.8/torch_lts.html
pip install -r requirements-logk.txt
```

### CPU Installation

For CPU-only environments:

``` bash
pip install torch==1.8.2+cpu -f https://download.pytorch.org/whl/lts/1.8/torch_lts.html
pip install -r requirements-logk.txt
```

Install PyTorch first, followed by the remaining dependencies.

## Running the Model

The main entry point is `batch_training_Ultra_light.ipynb`.

1.  **Configure paths.** Set `DATA_DIR` and `OUTPUT_DIR` in the notebook
    configuration cell.
2.  **Configure the encoder.** Set `PRETRAINED_ENCODER_CHECKPOINT` to
    the pretrained molecular Transformer checkpoint. Set
    `USE_PRETRAINED_ENCODER = False` to initialize the encoder from
    scratch.
3.  **Configure the vocabulary if needed.** Set `PRETRAINED_VOCAB` only
    when the vocabulary/fields object is stored separately from the
    checkpoint.
4.  **Preprocess the data.** Run the preprocessing workflow to generate
    the serialized training, validation, and test datasets.
5.  **Train the model.** Configure the pooling strategy, pH conditioning
    method, optimizer, and training hyperparameters, then execute
    training.
6.  **Evaluate the model.** Run validation-based checkpoint selection
    and independent test evaluation.

The `test()` function always uses the checkpoint with the lowest
`val_rmse` recorded in `log.csv`. Test-set metrics are not used for
checkpoint selection. The same validation-selected checkpoint is used
for validation prediction export and independent test evaluation.

## Model Configuration

The implemented regression architecture consists of a Transformer
encoder followed by a DNN regression head. Supported options include:

-   Molecular representation pooling: mean, CLS, and attention pooling.
-   pH conditioning: feature concatenation and FiLM.
-   pH-aware attention pooling.
-   Pretrained encoder loading and fine-tuning.
-   Encoder freezing and layer-wise learning rate decay (LLRD).

The repository does not include EMA, integrated gradients, Bayesian
neural networks, or heteroscedastic regression.

## Prediction Outputs

Prediction exports contain sample-level information and evaluation
metrics. Depending on the configured output workflow, sample-level
fields include:

-   `sample_id`: sample identifier.
-   `src`: input molecular sequence.
-   `tokens`: tokenized input.
-   `label`: experimental `log k`.
-   `prediction`: predicted `log k`.
-   `error`: prediction error.
-   `ros`: oxidant system identifier.

Evaluation metrics include RMSE, R², and other implemented regression
statistics. Embedding vectors, encoder embeddings, attention weights,
and attention maps are not exported or saved.

## Scope and Limitations

This repository covers the model-side workflow for pollutant--oxidant
reaction-rate prediction. Raw experimental data curation, literature
extraction, SMILES tokenization, and compound-disjoint dataset
partitioning are upstream tasks and are not implemented here.
Transformation-product prediction and reaction pathway generation are
also outside the scope of this repository.

## Validation and Reproducibility

The repository includes tests for DNN forward/backward operations,
regression metrics, and training utilities. A complete
preprocessing--training--testing run requires:

1.  A compatible Python and dependency environment.
2.  The six prepared source and target text files.
3.  A compatible pretrained molecular Transformer checkpoint, if
    pretrained initialization is enabled.
4.  Appropriate GPU or CPU resources.

The repository archive does not include the complete experimental
datasets or pretrained model checkpoints. The included tests therefore
do not, by themselves, establish end-to-end reproducibility of model
performance on the original experimental dataset.
