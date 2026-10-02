# AI-Powered Credit Card Fraud Detection System

**AML-3403 Capstone Project · Group 6 · Fall 2026**  
**Faculty Supervisor:** William Pourmajidi

Machine-learning prototype that classifies credit card transactions as **legitimate** or **potentially fraudulent**, with emphasis on class imbalance, proper evaluation metrics, and a reproducible workflow.

---

## Team

| Member | Student ID | Initial responsibility |
|--------|------------|------------------------|
| Jatin Vaghela | c0968267 | Team coordination, project planning |
| Pratikkumar Bhupendrabhai Chavda | c0968446 | Dataset research, requirements, technical planning |
| Amal Satheesan | c0959761 | ML approach research, data-analysis planning, documentation |
| Dev Pankajkumar Bajaniya | c0969392 | AI/ML workflow planning, technical research, implementation |

Week 1 Team Lead: **Jatin Vaghela**

---

## Project workflow (from proposal)

1. **Data collection** — identify and obtain a suitable transaction dataset  
2. **Data understanding** — inspect attributes, distributions, quality  
3. **Preprocessing** — clean, transform, split, scale, address imbalance  
4. **Exploratory analysis** — patterns between legitimate vs fraudulent  
5. **Model development** — train candidate classifiers  
6. **Evaluation** — precision, recall, F1, ROC-AUC, PR-AUC, confusion matrix  
7. **Fraud prediction** — classify new transactions via the selected workflow  
8. **Documentation** — experiments, results, limitations, future work  

---

## Repository structure

```text
├── AML3403_Group6_..._Project_Proposal.pdf   # Official proposal
├── MOM/                                      # Minutes of Meeting
├── weekly_report/                            # Weekly progress reports
├── config/config.yaml                        # Paths, data, models, metrics
├── data/
│   ├── raw/                                  # Place downloaded CSV here
│   └── processed/                            # Pipeline outputs (local)
├── notebooks/
│   ├── 01_data_exploration.ipynb
│   ├── 02_preprocessing.ipynb
│   └── 03_model_development.ipynb
├── src/
│   ├── data/          # load + preprocess
│   ├── features/      # feature helpers
│   ├── models/        # train + evaluate
│   ├── utils/
│   └── train_pipeline.py
├── models/            # saved .joblib artefacts
├── reports/figures/   # plots for reports
├── docs/
├── tests/
└── requirements.txt
```

---

## Setup

```bash
# 1. Create and activate a virtual environment (recommended)
python -m venv .venv

# Windows PowerShell
.\.venv\Scripts\Activate.ps1

# 2. Install dependencies
pip install -r requirements.txt

# 3. Add dataset
#    Download a credit card fraud CSV and save as:
#    data/raw/creditcard.csv
#    (or update config/config.yaml -> data.filename)

# 4. Run smoke tests (no dataset required)
pytest -q

# 5. After dataset is in place, run the full train/eval pipeline
python -m src.train_pipeline
```

Open notebooks from the project root (or add the project root to `PYTHONPATH`) so `import src...` works.

---

## Configuration

Edit `config/config.yaml` to control:

- Dataset filename and target column  
- Train / validation / test split sizes  
- Scaler and imbalance strategy (`smote` | `undersample` | `class_weight` | `none`)  
- Candidate models (`logistic_regression`, `random_forest`, `xgboost`)  
- Evaluation metrics  

---

## Scope

**In scope:** feasible fraud-detection prototype on an accessible dataset, within the AML-3403 timeline.  

**Out of scope (unless later approved):** live banking integration, real-time production transaction processing.

---

## Weekly reports & MOM

| Folder | Contents |
|--------|----------|
| `MOM/` | Weekly minutes of meeting |
| `weekly_report/` | Capstone weekly progress reports (see `Week_1_Report.docx`) |

---

## Immediate next steps (post Week 1 / Week 2)

- Finalize problem statement and detailed objectives  
- Identify and review candidate credit card fraud datasets  
- Review ML approaches and imbalance-aware evaluation metrics  
- Define sprint tasks and begin data exploration  
- Submit proposal for faculty review  
