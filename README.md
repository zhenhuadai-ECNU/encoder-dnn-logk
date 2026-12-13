# Encoder-DNN for Pollutant--Oxidant Reaction Rate Prediction

## Overview

This repository implements a Transformer encoder--DNN model to predict
second-order reaction rate constants (`log k`) for pollutant--oxidant
reactions in aqueous oxidation systems. Tokenized pollutant and oxidant
sequences, together with pH, are encoded and used for regression.

## Workflow

1.  Prepare tokenized molecular inputs and corresponding `log k` and pH
    values for the training, validation, and test sets.
2.  Preprocess the data into serialized PyTorch datasets.
3.  Train the Transformer encoder--DNN model, optionally initializing
    the encoder from a pretrained checkpoint.
4.  Select the checkpoint with the lowest validation RMSE and evaluate
    it on the independent test set.
5.  Export predictions and evaluation metrics.

## Input Data

Place the following six UTF-8 text files in the directory specified by
`DATA_DIR`:

``` text
src-train.txt    tgt-train.txt
src-val.txt      tgt-val.txt
src-test.txt     tgt-test.txt
```

Each source line contains one tokenized pollutant--oxidant input. Each
target line contains `log k` followed by pH, separated by a space. For
example:

``` text
-3.42 7.00
```

Source and target files must have matching line counts and sample order.

## Installation

Python 3.8 or earlier is required. The recommended environment is
PyTorch 1.8.2 with torchtext 0.9.1.

For CUDA 11.1:

``` bash
pip install torch==1.8.2+cu111 -f https://download.pytorch.org/whl/lts/1.8/torch_lts.html
pip install -r requirements-logk.txt
```

For CPU-only installation, replace the PyTorch installation command
with:

``` bash
pip install torch==1.8.2+cpu -f https://download.pytorch.org/whl/lts/1.8/torch_lts.html
```

## Run

Open `batch_training_Ultra_light.ipynb` and:

1.  Set `DATA_DIR` and `OUTPUT_DIR`.
2.  Set `PRETRAINED_ENCODER_CHECKPOINT` to use a pretrained encoder, or
    set `USE_PRETRAINED_ENCODER = False`.
3.  Run preprocessing, training, validation-based checkpoint selection,
    and test evaluation in order.

The final checkpoint is selected only by validation RMSE. Test-set
results are used for evaluation, not model selection.

## Outputs

The workflow exports sample-level predictions and evaluation metrics.
Embeddings and attention weights are not saved.
