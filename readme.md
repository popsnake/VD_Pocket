# VD_Pocket

This document describes how to use the **VD_Pocket** codebase, including data preprocessing, training, testing, and ablation study results.

## Code Overview

The VD_Pocket project provides a framework for protein–ligand pocket modeling and affinity prediction. 

## Usage

### 1. Data Preprocessing

Before training or testing, you need to preprocess the raw data.

```bash
python process.py
```

This script prepares all required inputs for downstream training and evaluation.

### 2. Training

To train the VD_Pocket model from scratch, run:

```bash
python train.py
```

This will train the full architecture using all available inputs.

### 3. Testing

After training, evaluate the model performance by running:

```bash
python test.py
```

The script reports standard regression metrics such as MAE and RMSE.



