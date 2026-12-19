# SECB3203 Group 11 Project — Pathogen Sequence Features

## Group Members
- **Lee Hui Zhen**
- **Tan Hui Shan**

> **Full Project Documentation:** See [`docs/project_overview.md`](docs/project_overview.md) for detailed Problem Statements, Objectives, Scopes, Pipeline Flowchart, Model Specifications, and Preliminary Results.

## Benchmark Reference
Paganini, J.A., Khatun, S., McAteer, S., Cowley, L., Greig, D.R., Gally, D.L., Jenkins, C. and Dallman, T.J. (2025). Predicting clinical outcome of *Escherichia coli* O157:H7 infections using explainable machine learning. *Microbial Genomics*, 11(12), 001591.

## Repository Structure
- `docs/project_overview.md`: Complete project documentation, Mermaid pipeline flowchart, and preliminary findings.
- `data/`: Benchmark bacterial k-mer feature matrix (`features.tsv`) and isolate metadata (`metadata.tsv`) from the public `MaGeneLearn` dataset.
- `src/simulate_rf.py`: AI simulation experiment (300 synthetic isolates) replicating the Paganini et al. (2025) RF workflow.
- `src/train_rf.py`: Benchmark pipeline verification on the public 180-isolate k-mer TSV dataset with `StratifiedGroupKFold` and Chi-square selection.
- `results/`: Generated evaluation metrics (`sim_metrics.csv`, `rf_metrics.csv`) and visualization plots (`*.png`).
- `AI_USE_LOG.md`: Log documenting generative AI assistance and verification steps.

## Setup and Run

### Windows (PowerShell / Command Prompt)
```powershell
py -3 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python src/simulate_rf.py
python src/train_rf.py
```

### Linux / macOS
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python src/simulate_rf.py
python src/train_rf.py
```

## Preliminary Results Preview

### 1. AI Simulation Experiment (`src/simulate_rf.py`)
![Simulation Accuracy Comparison](results/sim_accuracy_comparison.png)

### 2. Benchmark Pipeline Verification (`src/train_rf.py`)
![Benchmark Accuracy Comparison](results/rf_accuracy_comparison.png)
![Top 15 Predictive K-mer Features](results/rf_top15_features.png)
