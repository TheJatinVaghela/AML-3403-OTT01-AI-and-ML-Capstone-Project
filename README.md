# AI-Powered Credit Card Fraud Detection System

AML-3403 Capstone Project, Group 7, Fall 2026  
Faculty Supervisor: William Pourmajidi

Machine learning system that scores credit card transactions as legitimate or potentially fraudulent. The work focuses on class imbalance, leakage-safe preprocessing, and evaluation with precision, recall, F1, ROC-AUC, and PR-AUC rather than accuracy alone.

## Team and ownership

| Member | Student ID | Owns |
|--------|------------|------|
| Jatin Vaghela | c0968267 | Coordination, docs, `src/team.py`, course reports |
| Pratikkumar Bhupendrabhai Chavda | c0968446 | Dataset, `data_loader`, `preprocessing`, `prepare_dataset` |
| Amal Satheesan | c0959761 | EDA, `modeling` metrics/plots, `evaluate`, report reading |
| Dev Pankajkumar Bajaniya | c0969392 | `features`, `train`, `predict`, Streamlit `app/`, tests |

See `CONTRIBUTORS.md` and `docs/Developer_Log.md` for the full split. Every run, with its settings and results, is recorded in `docs/Research_Log.md`.

## What is implemented

- Dataset discovery and validation (`python -m src.validate_dataset`)
- Leakage-safe train / validation / test splits
- Imbalance experiments: `class_weight`, `random_under_sampler`, `smote`
- Models: Logistic Regression, Decision Tree, Random Forest, XGBoost
- Comparison reports, confusion matrices, ROC and PR curves
- Streamlit prediction dashboard (`app/app.py`)
- Automated tests under `tests/`

## Setup (one time)

```powershell
cd D:\AML-3403-OTT01-AI-and-ML-Capstone-Project
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## Commands to run the project and get results

### Option A: helper script (recommended)

Full train (all strategies, slower):

```powershell
.\scripts\run_project.ps1
```

Faster train (class_weight only):

```powershell
.\scripts\run_project.ps1 -Quick
```

Train then open the dashboard:

```powershell
.\scripts\run_project.ps1 -Quick -LaunchApp
```

### Option B: step by step

```powershell
# 0) activate venv first
.\.venv\Scripts\Activate.ps1

# 1) extract dataset (only needed once)
Expand-Archive -Path data\raw\creditcard.csv.zip -DestinationPath data\raw -Force

# 2) validate data (Pratik's path)
python -m src.validate_dataset

# 3) train models and write reports (Dev + Amal outputs)
#    quick:
python -m src.train --strategies class_weight
#    full comparison:
python -m src.train

# 4) re-score saved models
python -m src.evaluate

# 4b) duplicate audit + duplicates-kept baseline check (Pratik)
python -m src.duplicate_analysis

# 5) open dashboard
streamlit run app\app.py

# 6) run tests anytime
python -m pytest -q
```

### Where results appear

| Output | Path |
|--------|------|
| Trained models | `models\*.joblib` |
| Test comparison table | `reports\model_comparison.csv` |
| Validation table | `reports\validation_comparison.csv` |
| Experiment config | `reports\experiment_config.json` |
| Figures | `reports\figures\` |

How to read those files: `reports\README.md` (Amal).

## Repository layout

```text
CONTRIBUTORS.md      who owns what
MOM/                 minutes of meeting
weekly_report/       weekly progress reports
docs/                final report + developer log
config/              project settings
data/raw/            creditcard.csv.zip (extract before training)
notebooks/           EDA notebooks
src/                 load, preprocess, train, evaluate, predict
models/              saved pipelines after training
reports/             metrics and figures after training
app/                 Streamlit dashboard
scripts/             run_project.ps1
tests/               pytest suite
```

## Scope

In scope: feasible fraud-detection prototype on a public transaction dataset.

Out of scope unless later approved: live banking integration and production-scale processing.
