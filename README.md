# SECB3203 Group 11 Project — Pathogen Sequence Features

## Group Members
- **Lee Hui Zhen**
- **Tan Hui Shan**

## Benchmark Reference
Paganini, J.A., Khatun, S., McAteer, S., Cowley, L., Greig, D.R., Gally, D.L., Jenkins, C. and Dallman, T.J. (2025). Predicting clinical outcome of *Escherichia coli* O157:H7 infections using explainable machine learning. *Microbial Genomics*, 11(12), 001591.

## Repository Structure
- `data/`: Benchmark bacterial k-mer feature matrix (`features.tsv`) and isolate metadata (`metadata.tsv`) from the public `MaGeneLearn` dataset (Paganini et al., 2025).
- `src/train_rf.py`: Python script for sample alignment, phylogeny-aware train/test splitting (`StratifiedGroupKFold`), Chi-square (`chi2`) feature selection, Random Forest training, and visualization.
- `results/`: Generated evaluation metrics (`rf_metrics.csv`) and figures (`rf_accuracy_comparison.png`, `rf_confusion_matrix.png`, `rf_top15_features.png`).
- `AI_USE_LOG.md`: Log documenting generative AI assistance and verification steps.

## Setup and Run

### Windows (Command Prompt)
```cmd
python -m venv .venv
.venv\Scripts\activate.bat
pip install -r requirements.txt
python src/train_rf.py