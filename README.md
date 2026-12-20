# SECB3203 Group 11 Project — Pathogen Sequence Features

## Group Members
- **Lee Hui Zhen**
- **Tan Hui Shan**

> **Full Project Documentation:** See [`docs/project_overview.md`](docs/project_overview.md) for detailed Problem Statements, Objectives, Input/Process/Output Table, Mermaid Pipeline Flowchart, Model Specifications, and Complete Two-Stage Results.

## Benchmark Reference
Paganini, J.A., Khatun, S., McAteer, S., Cowley, L., Greig, D.R., Gally, D.L., Jenkins, C. and Dallman, T.J. (2025). Predicting clinical outcome of *Escherichia coli* O157:H7 infections using explainable machine learning. *Microbial Genomics*, 11(12), 001591.

## Repository Structure
- `docs/project_overview.md` & `docs/pipeline_flowchart.mmd`: Complete project documentation, Mermaid pipeline flowchart, and verified two-stage evaluation results.
- `data/`: Strictly read-only *E. coli* O157:H7 dataset (`jpaganini/rf_0157`): `2023_jp_complete_muvr_rf_max.tsv` (`1,030 × 1,665` MUVR k-mers), `2023_train_set_jp.tsv` (`817` train isolates, `508` `t5` clusters), and `2023_test_set_jp.tsv` (`213` test isolates, `119` `t5` clusters, `0` cluster overlap).
- `src/train_rf.py`: Leakage-free two-stage *E. coli* O157:H7 evaluation (**Stage 1:** 3-class `SYMP` [`BD`, `D`, `HUS`]; **Stage 2:** binary `SYMP H/L` [`H = BD + HUS` vs. `L = D`]) using `StratifiedGroupKFold` grouped by `t5` and `make_pipeline(SelectKBest(chi2, k=100), ...)`.
- `src/simulate_rf.py`: Controlled AI simulation experiment (`300` synthetic isolates × `400` binary k-mers across `60` clusters) verifying 15/15 planted signal recovery and the rare-class `HUS` bottleneck.
- `results/`: Generated cleaning logs (`rf_cleaning_log.csv`, `sim_cleaning_log.csv`), evaluation metrics (`rf_3class_metrics.csv`, `rf_binary_metrics.csv`, `rf_3class_vs_binary_summary.csv`, `sim_metrics.csv`), Top 15 feature CSVs, and PNG visualizations.
- `tests/test_pipeline.py`: Automated `pytest` suite covering read-only loading, `t5`/`SRA` zero-overlap assertions, `{0, 1}` validation, cleaning idempotency, immutability, and leakage-free `Pipeline` structure.
- `AI_USE_LOG.md`: Log documenting generative AI assistance, verification steps, and member sign-off.

## Setup and Run

### Windows (PowerShell / Command Prompt)
```powershell
py -3 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python src/simulate_rf.py
python src/train_rf.py
pytest -q
```

### Linux / macOS
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python src/simulate_rf.py
python src/train_rf.py
pytest -q
```

## Results Preview

### 1. Real *E. coli* O157:H7 — Stage 1: 3-Class Clinical Outcome (`SYMP`)
![Stage 1 — 3-Class Accuracy Comparison](results/rf_3class_accuracy_comparison.png)
![Stage 1 — 3-Class Top 15 Predictive K-mer Features](results/rf_3class_top15_features.png)

### 2. Real *E. coli* O157:H7 — Stage 2: Binary Risk Assessment (`SYMP H/L`)
![Stage 2 — Binary Accuracy Comparison](results/rf_binary_accuracy_comparison.png)
![Stage 2 — Binary Top 15 Predictive K-mer Features](results/rf_binary_top15_features.png)

### 3. AI Simulation Experiment (`src/simulate_rf.py`)
![Simulation Accuracy Comparison](results/sim_accuracy_comparison.png)
![Simulation Top 15 Predictive K-mer Features](results/sim_top15_features.png)
