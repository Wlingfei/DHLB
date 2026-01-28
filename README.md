# DHLB: Deep Hybrid Lipid Binder

A deep learning model for predicting protein-lipid binding sites using hybrid local and global features.

## Overview

DHLB combines multi-scale convolutional neural networks and transformer encoders to predict lipid-binding residues in protein sequences. The model integrates multiple protein features including ProtTrans embeddings, PSSM, HHM, secondary structure, and relative solvent accessibility.

## Setup

### Requirements

torch>=1.10.0

numpy>=1.21.0

scikit-learn>=1.0.0

tqdm>=4.62.0

### Create an environment

We highly recommend using a virtual environment for the installation of DHLB and its dependencies. A virtual environment can be created and (de)activated as follows by using [conda](https://conda.io/docs/):

```sh
# create
conda create -n DHLB_Env python=3.8
# activate
conda activate DHLB_Env
```

### Install DHLB

After creating and activating the environment, download and install DHLB from github:

```sh
git clone https://github.com/WLF-GIT8/DHLB.git
cd DHLB
pip install -r requirements.txt
```

## Get Started

### Dataset Format

The model expects input data in pickle format containing protein features:
- `prottrans`: ProtTrans embeddings (1024-dim)
- `pssm`: Position-Specific Scoring Matrix (20-dim)
- `hhm`: HHM profile (20-dim)
- `ss`: Secondary structure (6-dim)
- `rsa`: Relative solvent accessibility (1-dim)

### Training

To start the training, run the following command:

```bash
python train.py
```

The training script will:
- Load the dataset from `dataset.pkl`
- Train the model with the specified hyperparameters
- Save the best model to `best_model.pth` based on validation performance
- Use early stopping to prevent overfitting

### Prediction

For prediction, run the following command:

```bash
python predict.py
```

The prediction script will:
- Load the trained model from `best_model.pth`
- Select optimal threshold on validation set (target specificity = 0.9)
- Evaluate performance on test set
- Output metrics including AUROC, AUPRC, Accuracy, Precision, Recall, Specificity, and MCC

## Model Architecture

The model consists of three main components:

1. **Feature Embedding**: Transforms input features into a unified hidden dimension with gating mechanisms
2. **Local Feature Extraction**: Multi-scale convolutions capture adjacent residue patterns
3. **Global Feature Extraction**: Transformer encoder captures long-range dependencies
4. **Cross-modal Fusion**: Combines local and global features for final prediction

## Citation

If you use this code in your research, please cite our work.
