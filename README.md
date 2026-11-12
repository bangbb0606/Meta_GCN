# Meta_GCN

Semi‑supervised Graph Convolutional Network for Coastal Emerging Contaminants Risk Classification
Strict leakage‑free inductive cross‑validation pipeline for environmental pollutant assessment using molecular descriptors

## Project Overview

This repository presents **Meta_GCN**, a semi‑supervised GCN framework tailored for the risk classification of coastal emerging contaminants (CECs).
A carefully designed leakage‑free stratified k‑fold cross‑validation workflow with inductive graph construction is implemented:

## Repository Structure

```
Meta_GCN/
├── config.yaml                 # Global configuration for paths, model, training and graph hyperparameters
├── main.py                     # Entry point of the cross‑validation training pipeline
├── src/
│   ├── data_loader.py          # Load CSV dataset and parse feature and target columns
│   ├── graph_constructor.py    # Graph edge builder (RBF‑KNN / Pearson correlation)
│   ├── model.py                # Definition of the Meta_GCN architecture
│   ├── train.py                # Training loop, early stopping, inductive validation and K‑fold CV logic
│   ├── metrics.py              # Metric tracking and Excel export (Accuracy, Precision, Recall, F1, ROC‑AUC, PR‑AUC)
│   ├── analysis.py             # Post‑training analysis and visualization functions
│   ├── baselines.py            # Simpler baseline models compared with the same CV splits
│   └── stability.py            # Feature & pollutant importance stability across folds
├── results/                    # Auto‑generated output directory
│   ├── best_model_fold_*.pth   # Saved optimal model checkpoint for each fold
│   ├── cv_summary.xlsx         # Fold‑wise metrics with mean ± standard deviation
│   ├── baseline_cv_metrics.xlsx        # Baseline per‑fold metrics
│   ├── model_comparison_summary.xlsx   # Meta‑GCN vs baselines (mean ± std)
│   ├── model_comparison.png            # Grouped bar chart (mean ± std)
│   ├── feature_importance_stability.xlsx / .png   # Descriptor importance stability
│   ├── pollutant_importance_stability.xlsx / .png # Regional‑indicator stability
│   ├── feature_importance_cross_model.xlsx        # GCN gradient vs RF Gini agreement
│   ├── metrics_fold_*.xlsx
│   └── figures/                # High‑resolution figures for manuscripts
├── data/
│   └── pollutant_dataset.csv   # Input table of contaminant molecular descriptors and labels
├── requirements.txt            # Python dependency list
└── README.md
```

## Environment & Dependencies

Python version requirement: **3.9 ~ 3.11**

### Step 1: Install basic packages

```
pip install -r requirements.txt
```

Content of `requirements.txt`:

```
# Meta_GCN dependencies
python>=3.9,<3.12
torch>=2.0.0
torch-geometric>=2.4.0
pandas>=2.0.0
numpy>=1.24.0
scikit-learn>=1.2.0
scipy>=1.10.0
matplotlib>=3.7.0
seaborn>=0.12.0
pyyaml>=6.0
openpyxl>=3.1.0
```

### Step 2: Install PyTorch‑Geometric backend modules

PyTorch Geometric requires extra CUDA‑compiled wheels.
Take `torch‑2.0.0 + CUDA11.8` as an example:

```
pip install pyg_lib torch_scatter torch_sparse torch_cluster torch_spline_conv -f https://data.pyg.org/whl/torch-2.0.0+cu118.html
```

Please check the [official PyG website](https://pytorch-geometric.readthedocs.io/) and select the correct wheel matching your CUDA & PyTorch version.

## Configuration (`config.yaml`)

Tunable parameters:

1. File paths for input dataset and output results
2. Data settings: feature column list and target label column
3. Graph construction: `knn` or `correlation`, neighbour number `k`, Pearson correlation threshold
4. Model hyperparameters: hidden dimension, embedding dimension, GCN layer count, dropout rate
5. Training settings: learning rate, weight decay, epoch number, early‑stopping patience, cross‑validation fold number

## Quick Start

1. Prepare your CSV pollutant dataset and adjust parameters in `config.yaml`
2. Run the full pipeline

```
python -m src.main
```

3. Model checkpoints, metric tables and all figures will be automatically saved under the `results/` folder.



## Baseline comparison & importance stability

Running `python -m src.main` now also produces, after the GCN cross‑validation loop,
the analyses requested during peer review:

1. **Comparison with simpler baselines** (`src/baselines.py`). Logistic Regression,
   k‑Nearest Neighbours, Support Vector Machine, Random Forest and Gradient Boosting
   are evaluated with the *identical* stratified k‑fold splits and the same
   leakage‑free preprocessing (log1p fitted on the training fold only + RobustScaler).
   Per‑fold and mean±std metrics are written to `baseline_cv_metrics.xlsx`, and a
   grouped bar chart comparing every model (including Meta‑GCN) is saved as
   `model_comparison.png` / `model_comparison_summary.xlsx`.

2. **Feature importance stability** (`src/stability.py`). The gradient‑based
   descriptor importance is compared across folds via pairwise Spearman rank
   correlation and per‑feature mean±std rank (`feature_importance_stability.xlsx/.png`).
   The Random Forest Gini importance is additionally used as an independent,
   simpler‑model cross‑check (`feature_importance_cross_model.xlsx`).

3. **Pollutant ("regional indicator") importance stability**. Every pollutant is now
   scored on the full graph in *every* fold, so the ranking is directly comparable
   across folds. Pairwise Spearman rank correlation and top‑k Jaccard overlap
   (k = 10/20/30) are reported in `pollutant_importance_stability.xlsx/.png`.

These additions let the paper state quantitatively how stable the identified
regional indicators are, and show that the graph model is compared against
simpler benchmarks on equal footing.



## Citation

If you use the Meta_GCN pipeline in your research, please cite our relevant work on coastal emerging contaminant risk assessment.

## License

MIT License
