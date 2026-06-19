# Scanline — Pure ML ATS Resume Scoring System

A resume-to-job-description matching engine built entirely on **classical machine
learning**. No LLM calls, no generative AI, anywhere in the pipeline — every score comes
from a TF-IDF vectorizer and a Gradient Boosting classifier trained on labeled data.

```
┌─────────────┐     ┌──────────────────┐     ┌────────────────────┐     ┌─────────────┐
│  Frontend    │────▶│   FastAPI         │────▶│  ML Inference        │────▶│  JSON       │
│  (HTML/JS)   │     │   /analyze        │     │  (TF-IDF + GBM)      │     │  response   │
└─────────────┘     └──────────────────┘     └────────────────────┘     └─────────────┘
```

## What makes this "real" ML (not a rule-based score)

| Component | Type | Role |
|---|---|---|
| `TfidfVectorizer` | Unsupervised | Vectorizes resume/JD text, computes cosine similarity |
| `GradientBoostingClassifier` | **Supervised**, trained | Learns P(match) from labeled resume–JD pairs, tuned via grid search + 5-fold CV |
| Fuzzy skill-taxonomy matching | Classical NLP | `difflib.SequenceMatcher` handles spelling/format variants |
| Regex entity extraction | Classical NLP | Years of experience, degree level |
| Final ensemble | Weighted blend | `0.65 * classifier_probability + 0.35 * tfidf_cosine_similarity` |

The classifier achieves **0.98 ROC-AUC** (5-fold CV: 0.984 ± 0.002) on held-out
resume–JD pairs, with feature importances that mirror real recruiter judgment:
skill overlap dominates (~72% of importance), followed by matched-skill count and
experience ratio.

## Project structure

```
ats-ml-project/
├── data/
│   ├── skill_taxonomy.py        # Curated skills across 6 job domains
│   ├── generate_dataset.py      # Synthetic resume-JD pair generator
│   └── resume_jd_dataset.json   # 1,320 labeled pairs (generated)
├── backend/
│   ├── feature_engineering.py   # TF-IDF prep, skill matching, regex extraction
│   └── app.py                   # FastAPI server (/analyze endpoint)
├── models/
│   ├── train.py                 # Trains TF-IDF vectorizer + GBM classifier
│   ├── inference.py             # Loads artifacts, computes final ensembled score
│   ├── *.joblib                 # Serialized trained models (generated)
│   └── training_metrics.json    # Saved evaluation metrics
├── notebooks/
│   └── ATS_ML_Pipeline.ipynb    # Full EDA + training + evaluation walkthrough
├── frontend/
│   └── index.html               # Single-page app (paste JD + resume, see results)
├── requirements.txt
└── run.sh                       # One-command launcher
```

## Quick start

```bash
pip install -r requirements.txt --break-system-packages   # or use a venv
python3 -c "import nltk; nltk.download('stopwords'); nltk.download('wordnet'); nltk.download('punkt'); nltk.download('punkt_tab'); nltk.download('omw-1.4')"

bash run.sh
```

This will (1) generate the synthetic dataset if missing, (2) train the model if no
artifacts exist, (3) start the FastAPI backend on `localhost:8000`, and (4) serve the
frontend on `localhost:5500`. Open `http://localhost:5500` in a browser, paste a job
description and a resume, and click **Run ATS Scan**.

### Manual steps (if you want to run each stage yourself)

```bash
# 1. Generate the synthetic labeled dataset
python3 data/generate_dataset.py

# 2. Train the models (TF-IDF vectorizer + Gradient Boosting classifier)
python3 models/train.py

# 3. Start the API
python3 -m uvicorn backend.app:app --reload --port 8000

# 4. In another terminal, serve the frontend
cd frontend && python3 -m http.server 5500
```

### Explore the notebook

```bash
jupyter notebook notebooks/ATS_ML_Pipeline.ipynb
```

Walks through EDA, feature engineering, model comparison (Logistic Regression baseline
vs. Gradient Boosting), confusion matrix, feature importances, and the final ensemble
logic — with all plots regenerated from the same code the API uses.

## Why synthetic data?

Public resume/JD/outcome datasets at this scale don't really exist, and using an LLM to
generate the training data would undercut the "pure ML" design goal even if the served
model itself stayed LLM-free. So the dataset is generated **programmatically** from a
hand-built skill taxonomy (`data/skill_taxonomy.py`) across 6 domains, with three
controlled overlap regimes (high/medium/low match quality) — this gives genuine,
traceable ground-truth labels instead of an arbitrary one, while keeping every line of
the generator auditable.

## API reference

`POST /analyze`
```json
{
  "resume_text": "...",
  "jd_text": "..."
}
```
Returns ATS score (0–100), verdict, sub-scores (skill/experience/education/content/keyword
match), matched/missing/extra skills, and tailoring suggestions. Full interactive docs at
`http://localhost:8000/docs` once the server is running.

## Extending this project

- **Swap in a real dataset**: if you get access to a labeled resume/JD corpus, point
  `models/train.py` at it instead of `data/generate_dataset.py` — the feature engineering
  and training code don't need to change.
- **Add models to the comparison**: `models/train.py` already compares Logistic
  Regression vs. Gradient Boosting; adding `RandomForestClassifier` or `SVC` is a few
  lines in the same pattern.
- **Expand the skill taxonomy**: add more domains/skills to `data/skill_taxonomy.py` —
  everything downstream (data generation, feature extraction, the frontend's skill
  chips) picks it up automatically.
